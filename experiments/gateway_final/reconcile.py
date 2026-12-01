"""Reconcile closed launch reservations against stable Modal resource reports."""
import datetime as dt
from decimal import Decimal, ROUND_CEILING
import fcntl

from protocol import ART, load, save, sha


def buffered_cost(cost):
    return max(cost * Decimal("1.20"), cost + Decimal(".05")).quantize(Decimal(".01"), rounding=ROUND_CEILING)


def reconcile():
    snapshots = []
    for path in (ART / "billing").glob("*.json"):
        report = load(path)
        if report.get("workspace") == "connorcarpenter15" and "hourly_project_rows" in report:
            snapshots.append((dt.datetime.fromisoformat(report["observed_at_utc"]), path, report))
    snapshots.sort(key=lambda row: row[0])
    if not snapshots or dt.datetime.now(dt.timezone.utc) - snapshots[-1][0] > dt.timedelta(minutes=10):
        raise ValueError("Capture a current billing snapshot before reconciling reservations")
    ledger = ART / "accounting"
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        changes = []
        for path in sorted(ledger.glob("*.json")):
            entry = load(path)
            if entry["status"] != "closed":
                continue
            app_id = entry["app_id"]
            ended = dt.datetime.fromisoformat(entry["ended_utc"])
            latest = snapshots[-1][2]["project_cost_by_app_usd"].get(app_id)
            if latest is None:
                continue
            cost = Decimal(latest)
            bound = Decimal(str(entry["bound_usd"]))
            same_since = None
            for observed, source, report in snapshots:
                if observed < ended + dt.timedelta(minutes=10):
                    continue
                resources = {resource for row in report["hourly_project_rows"] if row["object_id"] == app_id
                             for resource in row["cost_by_resource"]}
                value = report["project_cost_by_app_usd"].get(app_id)
                if value is None or Decimal(value) != cost or not {"A10G", "L40S", "CPU", "Memory"} <= resources:
                    same_since = None
                elif same_since is None:
                    same_since = (observed, source)
            stable = same_since is not None and snapshots[-1][0] - same_since[0] >= dt.timedelta(minutes=10)
            updated = buffered_cost(cost)
            if not (cost > bound or (stable and updated < bound)):
                continue
            evidence = [snapshots[-1][1]]
            if stable:
                evidence.insert(0, same_since[1])
            entry.setdefault("closed_compute_bound_usd", entry["bound_usd"])
            entry["bound_usd"] = float(updated)
            entry["reconciliation"] = {"observed_resource_usd": str(cost),
                                       "observed_at_utc": snapshots[-1][0].isoformat(),
                                       "evidence_sha256": {p.name: sha(p) for p in evidence}}
            save(path, entry)
            changes.append((app_id, str(bound), str(updated)))
        return changes


if __name__ == "__main__":
    for app_id, previous, current in reconcile():
        print(app_id, "previous reservation USD", previous, "updated reservation USD", current)
