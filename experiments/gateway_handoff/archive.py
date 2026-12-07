"""Package worker outputs, training records and selected checkpoint checksums."""
import gzip
import hashlib
import subprocess
import tarfile

from data import HANDOFF, HERE, ROOT, WORK, load, save

RESULT = HERE / "results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(target, paths):
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0, compresslevel=3) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as archive:
            for path in sorted(paths):
                meta = tarfile.TarInfo(str(path.relative_to(WORK)))
                meta.size = path.stat().st_size
                with path.open("rb") as src:
                    archive.addfile(meta, src)
    tmp.replace(target)


def archive():
    frozen = load(RESULT / "freeze.json")
    raw = sorted(p for p in (WORK / "raw").glob("*/*/*.json.gz") if p.parent.name.endswith(("_train","_dev","_test")))
    banks = [WORK / "banks" / f"{split}.json.gz" for split in ("train", "dev", "test")]
    if len(raw) != 132 or not all(p.is_file() for p in banks):
        raise ValueError("Missing one or more worker shards or outcome banks")
    pack(RESULT / "worker-outputs.tar.gz", raw + banks)
    training = [load(WORK / "training" / f"{s}.json") for s in frozen["seeds"]]
    save(RESULT / "training.json.gz", training)
    weights = []
    for arm in ("gateway", "handoff", "combined"):
        spec = frozen["arms"][arm]
        for cfg in spec["configs"]:
            path = WORK / "checkpoints" / str(cfg["seed"]) / f"{arm}-{spec['step']}.pt"
            if digest(path) != cfg["checkpoint_sha256"]:
                raise ValueError(f"Weight file changed: {path}")
            weights.append(path)
    pack(WORK / "selected-adapters.tar.gz", weights)
    splits = {}
    for name in ("gsm8k_train", "math_train", "math_dev", "math_test"):
        filename = name + ".jsonl"
        source = f"{HANDOFF}:handoff-rl/data/splits_week5/{filename}"
        original = subprocess.check_output(["git","show",source], cwd=ROOT)
        sha = digest(ROOT/"data/splits"/filename)
        if sha != hashlib.sha256(original).hexdigest():
            raise ValueError(f"Historical split differs for {name}")
        splits[name] = sha
    save(RESULT / "provenance.json", dict(
        prediction_archive_sha256=digest(RESULT/"predictions.npz"),
        worker_archive_sha256=digest(RESULT/"worker-outputs.tar.gz"),
        historical_handoff_commit=HANDOFF, historical_split_sha256=splits,
        banks={p.name:digest(p) for p in banks}, worker_shards={str(p.relative_to(WORK)):digest(p) for p in raw},
        trainable_parameters=training[0]["trainable_parameters"], parameters_with_adapters=training[0]["model_parameters"],
        training_gpu=training[0]["gpu"], local_adapter_bundle_sha256=digest(WORK/"selected-adapters.tar.gz")))


if __name__ == "__main__":
    archive()
