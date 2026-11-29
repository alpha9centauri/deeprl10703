"""Pinned worker for direct answers and continuations. The client supplies no gold answers."""
import importlib.metadata
import os
import time

import modal

from common import chat_prefix, MODELS, VLLM_VERSION, TRANSFORMERS_VERSION

app = modal.App("gateway-final-math")
image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
         .entrypoint([])
         .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}")
         .add_local_python_source("common"))
cache = modal.Volume.from_name("gateway-final-hf-cache", create_if_missing=True)


@app.cls(image=image, gpu="A10", cpu=2, memory=8192, max_containers=1, min_containers=0,
         scaledown_window=2, timeout=600, startup_timeout=600, retries=0,
         volumes={"/root/.cache/huggingface": cache})
class Worker:
    worker: str = modal.parameter()
    revision: str = modal.parameter()
    block: str = modal.parameter()

    @modal.enter()
    def start(self):
        import torch
        import vllm
        from transformers import AutoTokenizer
        from vllm import LLM

        started = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(MODELS[self.worker], revision=self.revision)
        self.llm = LLM(model=MODELS[self.worker], revision=self.revision, tokenizer_revision=self.revision,
                       dtype="bfloat16", max_model_len=4096, max_num_seqs=64, seed=10703,
                       gpu_memory_utilization=0.85, generation_config="vllm")
        self.info = {"worker": self.worker, "model": MODELS[self.worker], "revision": self.revision,
                     "block": self.block, "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                     "cuda": torch.version.cuda, "vllm": vllm.__version__,
                     "transformers": importlib.metadata.version("transformers"),
                     "container": os.getenv("MODAL_TASK_ID"), "load_seconds": time.perf_counter()-started}

    @modal.method()
    def generate(self, rows, arm):
        from vllm import SamplingParams
        if arm not in ("direct", "prefix", "stay", "switch", "restart"):
            raise ValueError("Unknown arm")
        if arm in ("prefix", "stay") and self.worker != "medium" or arm in ("switch", "restart") and self.worker != "large":
            raise ValueError("Worker cannot perform this arm")
        prompts, params, inputs = [], [], []
        for row in rows:
            prompt = chat_prefix(self.tok, row["question"])
            ids = self.tok.encode(prompt, add_special_tokens=False)
            if arm == "stay":
                ids += row["prefix_ids"]
            if arm == "switch":
                text = prompt + row["prefix_text"]
                ids = self.tok.encode(text, add_special_tokens=False)
                if self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
                    raise ValueError("Switch changed the requested prefix")
            spent = row["prefix_tokens"] if arm in ("stay", "switch", "restart") else 0
            cap = min(256 if arm == "prefix" else 2048 - spent, 4096 - len(ids))
            if cap <= 0:
                raise ValueError("No context for generation")
            prompts.append({"prompt_token_ids": ids})
            inputs.append((ids, cap))
            params.append(SamplingParams(temperature=0.0, max_tokens=cap, seed=10703,
                                         logprobs=0 if arm == "prefix" else None,
                                         skip_special_tokens=True, spaces_between_special_tokens=False))
        start = time.perf_counter()
        generations = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
        answers = []
        for row, (prompt_ids, cap), request in zip(rows, inputs, generations, strict=True):
            sample = request.outputs[0]
            token_ids = list(sample.token_ids)
            result = {"id": row["id"], "text": sample.text, "token_ids": token_ids,
                      "input_tokens": len(prompt_ids), "limit": cap, "finish": sample.finish_reason}
            if arm == "prefix":
                result["logprobs"] = [pos[tid].logprob for tid, pos in zip(token_ids, sample.logprobs, strict=True)]
            if arm in ("stay", "switch", "prefix"):
                kw = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
                if self.tok.decode(prompt_ids + token_ids, **kw) != self.tok.decode(prompt_ids, **kw) + sample.text:
                    raise ValueError(f"Returned continuation changed the committed text on {row['id']}")
            answers.append(result)
        return {"provenance": self.info, "answers": answers, "arm": arm,
                "elapsed_s": time.perf_counter()-start, "call": modal.current_function_call_id()}
