"""Record project charges from Modal after worker generation has stopped."""
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

from modal import Workspace

from data import HERE, WORK, save


def capture(app_ids=None, receipt_path=None, private_path=None):
    ledger = [json.loads(line) for line in (WORK/"reservations.jsonl").read_text().splitlines()]
    if app_ids is not None:
        ledger = [row for row in ledger if row["app_id"] in app_ids]
        if {row["app_id"] for row in ledger} != set(app_ids) or not ledger:
            raise ValueError("Requested apps must have recorded reservations")
    ids = {row["app_id"] for row in ledger}
    start = min(datetime.fromisoformat(row["at"]) for row in ledger).replace(minute=0, second=0, microsecond=0)
    now = datetime.now(timezone.utc)
    end = now.replace(minute=0, second=0, microsecond=0)+timedelta(hours=1)
    workspace = Workspace.from_context()
    workspace.hydrate()
    states = json.loads(subprocess.check_output([str(Path(sys.executable).parent/"modal"),"app","list","--json"]))
    selected = [r for r in states if r["app_id"] in ids]
    if any(r["state"] != "stopped" or int(r["tasks"]) != 0 for r in selected) or len(selected) != len(ids):
        raise RuntimeError("A worker app is still running or missing from the status list")
    resources, apps = defaultdict(Decimal), defaultdict(Decimal)
    for row in workspace.billing.report(start=start, end=end, resolution="h"):
        if row.object_id in ids:
            apps[row.object_id] += row.cost
            for key, amount in row.cost_by_resource.items():
                resources[key] += amount
    cycle = workspace.billing.summary(cycle=now.strftime("%Y-%m"))
    rates = workspace.billing.rates()
    rates = {gpu: rates[key] for gpu,key in (("A10G","gpu_hour_cost_a10g"),("L40S","gpu_hour_cost_l40s"))}
    if not resources or not all(gpu in resources for gpu in rates):
        raise RuntimeError("Hourly GPU charges have not appeared yet")
    receipt = dict(observed_utc=now.isoformat(), project_metered_usd=str(sum(apps.values())),
                   resources_usd={k:str(v) for k,v in resources.items()}, apps_stopped=len(selected),
                   running_containers=sum(int(row["tasks"]) for row in selected),
                   workspace_billed_usd=str(cycle.billed_cost),
                   gpu_seconds={gpu:float(resources[gpu]*3600/rate) for gpu,rate in rates.items()})
    save(receipt_path or HERE/"results"/"billing.json", receipt)
    save(private_path or WORK/"billing-private.json", json.loads(json.dumps(dict(apps=apps, states=selected,
         workspace_cycle=asdict(cycle), reservations=ledger), default=str)))
    print(receipt)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diversity-app", action="append", help="Record a receipt for this diversity-study app")
    apps = parser.parse_args().diversity_app
    if apps:
        capture(apps, HERE / "results/diversity/billing.json", WORK / "diversity/billing-private.json")
    else:
        capture()
