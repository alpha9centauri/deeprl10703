"""Capture project resource costs and workspace credit adjustments across billing cycles."""
import argparse
import datetime as dt
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path

from modal import Volume, Workspace

from protocol import ART, load, save


START = dt.datetime(2026, 11, 29, tzinfo=dt.timezone.utc)
PROBES = {"ap-1lLjYvUZ56PG5YzT1SGhRG", "ap-EPyK9W0d2jxfXAvzWlWqWH"}


def snapshot(extra_ids):
    workspace = Workspace.from_context()
    workspace.hydrate()
    if workspace.name != "connorcarpenter15":
        raise ValueError(f"Expected the course workspace, found {workspace.name}")
    entries = [load(p) for p in (ART / "accounting").glob("*.json")]
    known = PROBES | set(extra_ids) | {e["app_id"] for e in entries if e.get("app_id")}
    cache = Volume.from_name("gateway-final-hf-cache", create_if_missing=False)
    cache.hydrate()
    now = dt.datetime.now(dt.timezone.utc)
    end = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    rows = workspace.billing.report(start=START, end=end, resolution="h", tag_names=["project"])
    by_app = defaultdict(Decimal)
    cache_cost = Decimal(0)
    resources = defaultdict(Decimal)
    project_rows = []
    for row in rows:
        if row.object_id == cache.object_id or row.object_id in known or row.tags.get("project") == "gateway-final":
            project_rows.append(asdict(row))
            if row.object_id == cache.object_id:
                cache_cost += row.cost
            else:
                by_app[row.object_id] += row.cost
            for resource, cost in row.cost_by_resource.items():
                resources[resource] += cost
    cycles = {}
    month = START.replace(day=1)
    while month <= now:
        name = month.strftime("%Y-%m")
        cycles[name] = asdict(workspace.billing.summary(cycle=name))
        month = (month + dt.timedelta(days=32)).replace(day=1)
    rates = workspace.billing.rates()
    hourly = {"A10G": rates["gpu_hour_cost_a10g"], "L40S": rates["gpu_hour_cost_l40s"]}
    return {
        "observed_at_utc": now.isoformat(), "workspace": workspace.name,
        "project_resource_cost_observed_usd": sum(by_app.values(), cache_cost),
        "model_cache_volume_id": cache.object_id, "model_cache_cost_observed_usd": cache_cost,
        "project_cost_by_app_usd": dict(by_app), "project_cost_by_resource_usd": dict(resources),
        "app_ids_without_billing_rows_yet": sorted(known - by_app.keys()),
        "gpu_seconds_from_resource_cost": {
            gpu: cost * 3600 / hourly[gpu] for gpu, cost in resources.items() if gpu in hourly
        },
        "gpu_hourly_rates_usd": hourly, "local_compute_reservation_usd": sum(e["bound_usd"] for e in entries),
        "workspace_billing_cycles": cycles, "hourly_project_rows": project_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = snapshot(args.app_id)
    save(args.output, json.loads(json.dumps(report, default=str)))
    print("Observed project resource cost in USD:", report["project_resource_cost_observed_usd"])
    for cycle, summary in report["workspace_billing_cycles"].items():
        print(cycle, "workspace billed USD:", summary["billed_cost"], "adjustments:", summary["adjustments"])
