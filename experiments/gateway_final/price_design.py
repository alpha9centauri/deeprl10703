"""Price shared-ID confirmation blocks using measured batch times and workspace rates."""
import argparse
from collections import defaultdict
from decimal import Decimal
import math
from pathlib import Path

import joblib
import numpy as np

from protocol import ART, load, save, sha
from policies import decide, read_scored
from collect import CONSERVATIVE_HOURLY_USD
from reconcile import buffered_cost


def price(freeze, banks, rates, counts, blocks, audit, shard):
    reg = load(freeze / "freeze.json")
    dev = read_scored([ART / path for path in reg["dev"]], "dev")
    family = reg["primary"]["family"]
    model_path = freeze / f"{family}.joblib"
    if sha(model_path) != reg["models_sha256"][family]:
        raise ValueError("Frozen model changed")
    chosen = decide(joblib.load(model_path), dev, reg["primary"]["rule"])
    eligible = np.array([r["eligible"] for r in dev], dtype=bool)
    times, loads = defaultdict(list), defaultdict(dict)
    overhead = []
    accounting = {e["app_id"]: e for path in (ART / "accounting").glob("*.json")
                  if (e := load(path)).get("app_id")}
    for bank in banks:
        manifest = load(bank / "manifest.json")
        if manifest["status"] != "complete" or manifest["settings"]["shard"] != shard:
            raise ValueError("Calibrate from complete banks with the planned shard size")
        generation_s = 0.
        containers = {}
        for name, expected in manifest["outputs_sha256"].items():
            if sha(bank / name) != expected:
                raise ValueError(f"Corrupt timing source in {bank / name}")
            batch = load(bank / name)
            if not batch["answers"]:
                continue
            tag = name.rsplit("-", 1)[0]
            times[tag].append(batch["elapsed_s"])
            generation_s += batch["elapsed_s"]
            info = batch["provenance"]
            containers[info["container"]] = info["load_seconds"]
            loads[info["worker"]][info["container"]] = info["load_seconds"]
        entry = accounting[manifest["app_id"]]
        overhead.append(max(0., entry["elapsed_s"] - generation_s - sum(containers.values())))
    p90 = {tag: float(np.quantile(samples, .9)) for tag, samples in times.items()}
    cold = {worker: max(by_container.values()) for worker, by_container in loads.items()}
    per_hour = {w: float(rates["gpu_hour_cost_" + gpu]) + 4 * float(rates["cpu_hour_cost"]) +
                32 * float(rates["mem_gib_hour_cost"]) for w, gpu in [("medium", "a10g"), ("large", "l40s")]}
    designs = []
    for n in counts:
        audit_n = min(audit, n)
        stages = [("medium-direct", 1.), ("large-direct", 1.)]
        if family == "A":
            stages.extend([("medium-direct", float((~chosen).mean())), ("large-direct", float(chosen.mean()))])
            if "B" in reg["models_sha256"]:
                p = audit_n / n
                stages.extend([("medium-prefix", p), ("medium-stay", p * eligible.mean()),
                               ("large-switch", p * eligible.mean())])
        else:
            p = audit_n / n
            stay = float((eligible & ~chosen).mean())
            switch = float((eligible & chosen).mean())
            stages.extend([("medium-prefix", 1.), ("medium-stay", stay + p * switch),
                           ("large-switch", switch + p * stay)])
        seconds = {w: cold[w] + max(overhead) for w in cold}
        prefix_seconds = 0.
        for tag, p in stages:
            # Price each nonempty action batch as a full observed batch.
            q, remainder = divmod(n, shard)
            batches = q * (1 - (1 - p)**shard) + (1 - (1 - p)**remainder)
            seconds[tag.split("-")[0]] += batches * p90[tag]
            if tag == "medium-prefix" and batches > 0:
                prefix_seconds = cold["medium"] + max(overhead) + batches * p90[tag]
        if audit_n:
            timed = ["large-direct", "medium-direct", "large-direct"] if family == "A" else [
                "medium-prefix", "medium-stay", "large-switch", "large-direct"]
            for tag in timed:
                seconds[tag.split("-")[0]] += p90[tag]
                if tag == "medium-prefix":
                    prefix_seconds += p90[tag]
        # The large worker starts after all checkpoint decisions. Both workers then serve concurrently.
        wall_seconds = max(seconds["medium"], prefix_seconds + seconds["large"])
        minutes = math.ceil(1.2 * wall_seconds / 60 + 2)
        gross = 1.2 * sum((seconds[w] + 120) * per_hour[w] / 3600 for w in seconds)
        reservation = (minutes + 2) * CONSERVATIVE_HOURLY_USD / 60
        settled_forecast = min(reservation, float(buffered_cost(Decimal(str(gross)))))
        for k in blocks:
            designs.append({"count": n, "blocks": k, "audit": audit_n, "minutes_per_block": minutes,
                            "projected_compute_usd": gross * k, "initial_reservation_usd_per_block": reservation,
                            "peak_reservation_with_settled_prior_blocks_usd": (k - 1) * settled_forecast + reservation,
                            "sum_of_initial_reservations_usd": reservation * k})
    return {"freeze_sha256": sha(freeze / "freeze.json"), "shard": shard,
            "calibration_app_ids": [load(p / "manifest.json")["app_id"] for p in banks],
            "batch_p90_seconds": p90, "max_worker_cold_seconds": cold, "max_other_seconds_per_app": max(overhead),
            "hourly_worker_rates_at_cpu_memory_caps": per_hour,
            "method": "Full-batch p90 for each nonempty action using dev routing fractions. Maximum observed cold start and app overhead per worker. Wall time includes all prefixes followed by concurrent GPU queues. The price includes both queues, a 20% margin and shutdown time.",
            "designs": designs}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("freeze", type=Path)
    cli.add_argument("--banks", type=Path, nargs="+", required=True)
    cli.add_argument("--rates", type=Path, required=True)
    cli.add_argument("--counts", type=int, nargs="+", required=True)
    cli.add_argument("--blocks", type=int, nargs="+", default=[1, 3, 5])
    cli.add_argument("--audit", type=int, required=True)
    cli.add_argument("--shard", type=int, default=50)
    a = cli.parse_args()
    if min(a.counts + a.blocks + [a.shard]) <= 0 or a.audit < 0:
        cli.error("Invalid sample, audit or block count")
    save(a.freeze / "cost-designs.json", price(a.freeze, a.banks, load(a.rates), a.counts, a.blocks, a.audit, a.shard))
