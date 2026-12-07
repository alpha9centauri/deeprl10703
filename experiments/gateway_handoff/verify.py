"""Check the prefix boundary and replay deployed test decisions from the stored records."""
import numpy as np
from transformers import AutoTokenizer

from data import HERE, PREFIX, WORK, load, save
from prompt_baseline import MODEL, REVISION

RESULT = HERE / "results"


def verify_prefixes(sources, tok):
    total, eligible = 0, 0
    for source in sources:
        for row in load(source)["rows"]:
            total += 1
            if row["tokens"] <= PREFIX:
                if row.get("prefix_ids") or row.get("prefix"):
                    raise ValueError("A finished small answer acquired a checkpoint")
                continue
            eligible += 1
            ids = row["prefix_ids"]
            decoded = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).rstrip("\ufffd")
            if len(ids) != PREFIX or decoded != row["prefix"] or not row["text"].startswith(decoded):
                raise ValueError(f"Invalid emitted prefix for {row['id']}")
    return total, eligible


def verify():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    sources = [p for p in sorted((WORK / "raw/small").glob("*/*.json.gz"))
               if p.parent.name.endswith(("_train", "_dev", "_test"))]
    total, eligible = verify_prefixes(sources, tok)
    estimates, freeze = load(RESULT/"estimates.json"), load(RESULT/"freeze.json")
    with np.load(RESULT/"predictions.npz", allow_pickle=False) as array:
        y_s, y_b, t_s, t_b = array["outcomes"].T
        ids = array["ids"]
        comparisons = 0
        for arm in ("gateway", "handoff", "combined"):
            matched = estimates["systems"][arm]["matched"]
            if abs(matched["accuracy"]-(float(y_s.mean(dtype=float))+matched["rescue"]-matched["harm"])) > 1e-8:
                raise ValueError("Changes in correctness do not equal rescues minus harms")
            if abs(matched["cost"]-estimates["target"]) > 1e-7:
                raise ValueError("Matched costs differ")
            for param, logits, reported in zip(freeze["arms"][arm]["configs"], array[arm],
                    estimates["systems"][arm]["deployed_by_seed"], strict=True):
                idx = param["deployment_index"]
                early, late = (cut[idx] for cut in param["thresholds"])
                correct = cost = 0.
                for i in range(len(ids)):
                    if arm != "handoff" and logits[i, 0] > early:
                        correct += float(y_b[i])
                        cost += 5*float(t_b[i])
                    elif arm != "gateway" and t_s[i] > PREFIX and logits[i, 1] > late:
                        correct += float(y_b[i])
                        cost += PREFIX+5*float(t_b[i])
                    else:
                        correct += float(y_s[i])
                        cost += float(t_s[i])
                if abs(correct/len(ids)-reported["accuracy"]) > 1e-8 or abs(cost/len(ids)-reported["cost"]) > 1e-8:
                    raise ValueError(f"Per-question replay failed for {arm}/{param['seed']}")
                comparisons += len(ids)
    save(RESULT/"validation.json", dict(small_completions_checked=total, exact_prefixes_checked=eligible,
                                        test_questions=len(ids), deployed_policy_outcomes_checked=comparisons))


if __name__ == "__main__":
    verify()
