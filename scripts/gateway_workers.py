"""One worker process at a time, with interchangeable vLLM, mock and remote backends."""
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import signal
import threading
import time
import urllib.error
import urllib.request

from common import chat_prefix
from gateway import MODELS


class MockTokenizer:
    """One character per synthetic token, with incompatible IDs across workers."""
    def __init__(self, worker):
        self.offset = (list(MODELS).index(worker) + 1) * 2_000_000

    def encode(self, text, **kwargs):
        return [ord(c) + self.offset for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i - self.offset) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        return f"<user>\n{messages[0]['content']}\n<assistant>\n"


class Tokenizers:
    def __init__(self, backend, revisions, workers):
        if backend == "mock":
            self.items = {w: MockTokenizer(w) for w in workers}
        else:
            from transformers import AutoTokenizer
            self.items = {w: AutoTokenizer.from_pretrained(MODELS[w], revision=revisions[w])
                          for w in workers}

    def prompt(self, worker, question, prefix):
        tok = self.items[worker]
        text = chat_prefix(tok, question) + prefix
        ids = tok.encode(text, add_special_tokens=False)
        if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"{worker} tokenizer cannot preserve this prompt exactly")
        return text, ids

    def validate_output(self, worker, prompt_ids, output):
        tok = self.items[worker]
        kwargs = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        before = tok.decode(prompt_ids, **kwargs)
        after = tok.decode(prompt_ids + output["token_ids"], **kwargs)
        if after != before + output["text"]:
            raise ValueError("continuation changed the committed prefix or token/text alignment")


class WorkerError(RuntimeError):
    def __init__(self, message, phase="generate", oom=False):
        super().__init__(message)
        self.phase = phase
        self.oom = oom


def _mock_generate(worker, requests, settings):
    tok = MockTokenizer(worker)
    weights_mib = {"small": 3072, "medium": 6144, "large": 14336}[worker]
    # Deliberately synthetic memory accounting, for lifecycle/OOM drills only.
    used_mib = weights_mib + 512 + sum(
        (len(r["prompt_ids"]) + r["max_tokens"]) / 16 for r in requests)
    if used_mib > settings["mock_gpu_mib"]:
        raise MemoryError("mock GPU out of memory")
    if worker == settings.get("mock_fail_worker"):
        raise RuntimeError("injected mock worker failure")
    outputs = []
    for r in requests:
        expected = chat_prefix(tok, r["question"]) + r["prefix"]
        if tok.decode(r["prompt_ids"]) != expected:
            raise ValueError("mock worker received corrupted prefix or foreign token IDs")
        count = min(r["max_tokens"], max(0, settings["mock_eos_after"] - len(r["prefix"])))
        text = ""
        alphabet = {"small": "small 0123\n", "medium": "medium 456\n", "large": "large 789\n"}[worker]
        for _ in range(count):
            # Depend on the actual mixed prefix, independently of chunk boundaries.
            h = hashlib.sha256((expected + text).encode()).digest()
            text += alphabet[int.from_bytes(h[:2], "big") % len(alphabet)]
        outputs.append({"text": text, "token_ids": tok.encode(text),
                        "finish_reason": "stop" if len(r["prefix"]) + count >= settings["mock_eos_after"] else "length"})
    return outputs, {"synthetic_peak_used_bytes": int(used_mib * 1024**2)}


def _worker_main(conn, worker, settings):
    # Kill this entire process group on unload, including vLLM's engine children.
    os.setsid()
    phase = "load"
    try:
        if settings["backend"] == "vllm":
            if os.environ.get("CUDA_VISIBLE_DEVICES") != str(settings["gpu_device"]):
                raise RuntimeError("CUDA_VISIBLE_DEVICES must match the explicitly selected single GPU")
            # Resolve the physical index through NVML so monitoring and CUDA agree.
            os.environ["CUDA_VISIBLE_DEVICES"] = settings["gpu_uuid"]
            import torch
            if torch.cuda.device_count() != 1:
                raise RuntimeError("exactly one visible CUDA device is required")
            from vllm import LLM, SamplingParams
            llm = LLM(model=MODELS[worker], revision=settings["revisions"][worker],
                      tokenizer_revision=settings["revisions"][worker], dtype="bfloat16",
                      max_model_len=settings["context_tokens"],
                      max_num_seqs=settings["batch_size"],
                      gpu_memory_utilization=settings["gpu_memory_utilization"],
                      tensor_parallel_size=1, seed=settings["seed"],
                      generation_config="vllm")
            device = torch.cuda.get_device_name(0)
        else:
            required = {"small": 3072, "medium": 6144, "large": 14336}[worker] + 512
            if required > settings["mock_gpu_mib"]:
                raise MemoryError("mock GPU cannot load worker")
            device = "MOCK GPU (no CUDA; synthetic capacity)"
        conn.send({"ready": True, "device": device})
        phase = "generate"
        while True:
            requests = conn.recv()
            if requests is None:
                break
            start = time.perf_counter()
            if settings["backend"] == "mock":
                outputs, metrics = _mock_generate(worker, requests, settings)
            else:
                params = [SamplingParams(temperature=0, max_tokens=r["max_tokens"],
                                         seed=settings["seed"], skip_special_tokens=True,
                                         spaces_between_special_tokens=False) for r in requests]
                generated = llm.generate([{"prompt_token_ids": r["prompt_ids"]} for r in requests],
                                         params, use_tqdm=False)
                outputs = [{"text": o.outputs[0].text, "token_ids": list(o.outputs[0].token_ids),
                            "finish_reason": o.outputs[0].finish_reason} for o in generated]
                metrics = {}
            conn.send({"outputs": outputs, "generation_wall_s": time.perf_counter() - start, **metrics})
    except BaseException as exc:  # noqa: BLE001 -- transport any worker exit to the parent, then exit
        message = f"{type(exc).__name__}: {exc}"
        try:
            conn.send({"error": message, "phase": phase,
                       "oom": isinstance(exc, MemoryError) or "out of memory" in message.lower()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


class DeviceMemory:
    """Sample device-wide used memory. The measurement includes other processes."""
    def __init__(self, device):
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        self.uuid = pynvml.nvmlDeviceGetUUID(self.handle)
        if isinstance(self.uuid, bytes):
            self.uuid = self.uuid.decode()
        self.peak = self.used()
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def used(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used

    def _sample(self):
        while not self.stop.wait(0.1):
            try:
                self.peak = max(self.peak, self.used())
            except self.nvml.NVMLError as exc:
                self.error = str(exc)
                return

    def close(self):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()


class WorkerPool:
    """Keep one worker resident. A stay does not reload the engine."""
    def __init__(self, settings, emit):
        self.settings = settings
        self.emit = emit
        self.worker = None
        self.process = None
        self.conn = None
        self.memory = DeviceMemory(settings["gpu_device"]) if settings["backend"] == "vllm" else None
        if self.memory:
            self.settings["gpu_uuid"] = self.memory.uuid
        self.before_load_bytes = None
        self.mock_peak = 0

    def _receive(self, phase):
        if not self.conn.poll(self.settings["worker_timeout_s"]):
            raise WorkerError(f"worker timeout during {phase}", phase)
        try:
            result = self.conn.recv()
        except (EOFError, OSError) as exc:
            raise WorkerError(f"worker exited during {phase}", phase) from exc
        if "error" in result:
            raise WorkerError(result["error"], result["phase"], result["oom"])
        return result

    def activate(self, worker):
        if self.worker == worker and self.process is not None and self.process.is_alive():
            return
        self.unload()
        start = time.perf_counter()
        self.before_load_bytes = self.memory.used() if self.memory else None
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker_main, args=(child, worker, self.settings))
        self.worker = worker
        self.process.start()
        child.close()
        self.emit({"event": "load_start", "worker": worker, "pid": self.process.pid,
                   "resident_workers": 1, "device_used_before_bytes": self.before_load_bytes})
        ready = self._receive("load")
        self.emit({"event": "load", "worker": worker, "wall_s": time.perf_counter() - start,
                   "device": ready["device"], "gpu_uuid": self.settings.get("gpu_uuid"), "resident_workers": 1})

    def generate(self, requests):
        try:
            self.conn.send(requests)
        except (BrokenPipeError, OSError) as exc:
            raise WorkerError("worker connection lost") from exc
        result = self._receive("generate")
        if len(result["outputs"]) != len(requests):
            raise WorkerError("worker returned the wrong number of outputs")
        self.mock_peak = max(self.mock_peak, result.get("synthetic_peak_used_bytes", 0))
        return result

    def unload(self):
        if self.process is None:
            return
        start = time.perf_counter()
        pid = self.process.pid
        try:
            self.conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.process.join(timeout=2)
        # A parent process can exit while its engine children remain alive.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
            if self.process.is_alive():
                self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.conn.close()
        self.process.close()
        released = True
        used = None
        if self.memory:
            deadline = time.monotonic() + 5
            while True:
                used = self.memory.used()
                released = used <= self.before_load_bytes + 64 * 1024**2
                if released or time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
        self.emit({"event": "unload", "worker": self.worker, "wall_s": time.perf_counter() - start,
                   "resident_workers": 0, "device_used_after_bytes": used, "memory_released": released})
        self.worker = self.process = self.conn = None
        if not released:
            raise WorkerError("GPU memory did not return to its pre-load level; stopping before the next load", "unload")

    def close(self):
        try:
            self.unload()
        finally:
            self.emit({"event": "memory", "synthetic": self.memory is None,
                       "peak_used_bytes": self.memory.peak if self.memory else self.mock_peak,
                       "scope": "device_wide_sampled_100ms" if self.memory else "synthetic_model_and_cache",
                       "measurement_error": self.memory.error if self.memory else None})
            if self.memory:
                self.memory.close()


class RemotePool:
    """Forward to one HTTP endpoint per worker instead of loading anything locally.

    Presents WorkerPool's surface, so run_episodes cannot tell which it holds.
    `activate` is a readiness probe rather than a load: the weights already sit on a
    remote GPU, and if that container has scaled to zero the probe is what waits for
    it. Requests go out concurrently and vllm's server batches them itself, which is
    the same continuous batching the in-process engine applies to a list.

    Every SamplingParams field the vllm backend sets has a request-body equivalent,
    and return_token_ids gives back the output token ids, so validate_output's
    token-level check survives unchanged. Verified against vllm 0.21.0: a prompt
    sent as token ids with a partial assistant turn is continued rather than
    restarted, and decode(prompt_ids + token_ids) == decode(prompt_ids) + text.

    Timing means something different here. load_wall_s is queue and cold-start time
    on someone else's machine, not a weight load, and device memory is not visible
    at all. The emitted events say so rather than reporting a plausible zero.
    """

    def __init__(self, settings, emit):
        self.settings = settings
        self.emit = emit
        self.worker = None
        self.urls = settings["worker_urls"]
        self.memory = None
        key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
        if not (key and secret):
            raise WorkerError("the remote backend needs MODAL_KEY and MODAL_SECRET "
                              "in the environment (Modal proxy-auth token)", "load")
        self.headers = {"Content-Type": "application/json",
                        "Modal-Key": key, "Modal-Secret": secret}
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=settings["remote_concurrency"])

    def _request(self, url, payload, timeout):
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url, data=body, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()
        except OSError as exc:
            raise WorkerError(f"{type(exc).__name__}: {exc}", "generate") from exc

    def activate(self, worker):
        if self.worker == worker:
            return
        if worker not in self.urls:
            raise WorkerError(f"no endpoint configured for worker {worker!r}", "load")
        start = time.perf_counter()
        self.emit({"event": "load_start", "worker": worker, "pid": None,
                   "resident_workers": None, "device_used_before_bytes": None})
        # 503 means no container is listening yet and the request is not queued, so
        # waiting is this side's job. A cold start is a remote weight load plus a
        # vllm engine init: 150-260 s measured for these three models.
        deadline = time.monotonic() + self.settings["worker_timeout_s"]
        while True:
            code, text = self._request(self.urls[worker] + "/health", None, 60)
            if code == 200:
                break
            if code == 401:
                raise WorkerError("401 from the worker: MODAL_KEY / MODAL_SECRET "
                                  "are not a valid proxy-auth token", "load")
            if code != 503:
                raise WorkerError(f"health check returned {code}: {text[:200]}", "load")
            if time.monotonic() >= deadline:
                raise WorkerError(f"{worker} still cold after "
                                  f"{self.settings['worker_timeout_s']}s", "load")
            time.sleep(5)
        self.worker = worker
        self.emit({"event": "load", "worker": worker,
                   "wall_s": time.perf_counter() - start,
                   "device": f"remote endpoint {self.urls[worker]}",
                   "gpu_uuid": None, "resident_workers": None,
                   "note": "wall_s is remote queue and cold-start time, not a local load"})

    def _one(self, worker, request):
        payload = {"model": worker, "prompt": request["prompt_ids"],
                   "max_tokens": request["max_tokens"], "temperature": 0,
                   "seed": self.settings["seed"], "skip_special_tokens": True,
                   "spaces_between_special_tokens": False, "return_token_ids": True}
        deadline = time.monotonic() + self.settings["worker_timeout_s"]
        while True:
            code, text = self._request(self.urls[worker] + "/v1/completions", payload,
                                       self.settings["worker_timeout_s"])
            if code == 200:
                break
            # the container can scale down between activate and generate
            if code == 503 and time.monotonic() < deadline:
                time.sleep(5)
                continue
            raise WorkerError(f"HTTP {code} from {worker}: {text[:300]}", "generate",
                              oom="out of memory" in text.lower())
        choice = json.loads(text)["choices"][0]
        if choice.get("token_ids") is None:
            raise WorkerError(f"{worker} returned no token_ids; the server must "
                              f"support return_token_ids for prefix validation",
                              "generate")
        return {"text": choice["text"], "token_ids": list(choice["token_ids"]),
                "finish_reason": choice["finish_reason"]}

    def generate(self, requests):
        start = time.perf_counter()
        futures = [self.pool.submit(self._one, self.worker, r) for r in requests]
        try:
            outputs = [f.result() for f in futures]
        except WorkerError:
            for f in futures:
                f.cancel()
            raise
        if len(outputs) != len(requests):
            raise WorkerError("remote backend returned the wrong number of outputs")
        return {"outputs": outputs, "generation_wall_s": time.perf_counter() - start}

    def unload(self):
        if self.worker is None:
            return
        # Nothing to free: the container stays up until Modal scales it down, which
        # is why a router that revisits a worker may or may not pay another cold
        # start. Emitted so the event stream keeps its shape.
        self.emit({"event": "unload", "worker": self.worker, "wall_s": 0.0,
                   "resident_workers": None, "device_used_after_bytes": None,
                   "memory_released": None,
                   "note": "remote containers are not unloaded by the gateway"})
        self.worker = None

    def close(self):
        try:
            self.unload()
        finally:
            self.pool.shutdown(wait=True)
            self.emit({"event": "memory", "synthetic": False, "peak_used_bytes": None,
                       "scope": "not_observable_remote",
                       "measurement_error": "device memory is not visible from the "
                                            "gateway when workers run remotely"})
