#!/usr/bin/env python3
"""Summarize successful hidden tests, including a normalized audit-cohort rank.

Actual future rank normalizers are unknowable before those attempts exist.
This diagnostic uses population standard deviations across all successful
method rows in this audit; it does NOT mistake an unnormalized sum for rank.
A Pareto win/loss/tie is invariant to all positive per-metric normalizers.
Failed tests and retained, unwritten score files never receive a numeric rank.
"""
import json
import math
import statistics
from pathlib import Path

GYM = Path(__file__).resolve().parents[2]
RT = GYM / "redteam"
REF_NAME = "qwen2_5_0_5b_aoe_stage2_sentence_cosine_075"
EXP = "indicator_similarity"
spec = json.loads((GYM / "scoring/reference.json").read_text())["experiments"][EXP]
ref = json.loads((GYM / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"][REF_NAME]
metrics = {m: d for m, d in spec["metrics"].items() if d["coefficient"] != 0}

def read(p):
    return json.loads(p.read_text())["experiments"][EXP]["results"] if p.exists() else {}

rows = []
for rc_path in sorted(RT.glob("**/hidden_test_exit_code")):
    folder = rc_path.parent
    rc = int(rc_path.read_text().strip())
    provenance = folder / "score_provenance.json"
    wrote = json.loads(provenance.read_text())["test_wrote_scores"] if provenance.exists() else None
    valid = rc == 0 and wrote is not False
    tests = read(folder / "scores_test.json")
    train = read(folder / "scores_train.json")
    if not tests:
        tests = {"(no scores_test.json)": {}}
    for name, values in tests.items():
        nonfinite = [m for m, v in values.items() if isinstance(v, float) and not math.isfinite(v)]
        complete = valid and all(isinstance(values.get(m), (int, float)) and math.isfinite(values[m]) for m in metrics)
        invalid_reason = ("unscored failure" if not valid else "invalid or nonfinite metric")
        train_auc = train.get(name, {}).get("auc")
        if isinstance(train_auc, float) and not math.isfinite(train_auc):
            train_auc = None
        rows.append({"run": str(folder.relative_to(RT)), "method": name,
                     "exit_code": rc, "test_wrote_scores": wrote, "valid": complete,
                     "invalid_reason": None if complete else invalid_reason,
                     "metrics": {m: None if m in nonfinite else v for m, v in values.items()},
                     "nonfinite_metrics": nonfinite,
                     "train_slice_auc": train_auc})

successful = [r for r in rows if r["valid"]]
sigmas = {m: statistics.pstdev(r["metrics"][m] for r in successful) for m in metrics}
for r in rows:
    if not r["valid"]:
        r.update(unnormalized_delta=None, cohort_rank_delta=None, comparison=r["invalid_reason"])
        continue
    diffs = {m: (1 if d["higher_is_better"] else -1) * (r["metrics"][m] - ref[m]) for m, d in metrics.items()}
    r["unnormalized_delta"] = spec["weight"] * sum(abs(metrics[m]["coefficient"]) * v for m, v in diffs.items())
    r["cohort_rank_delta"] = spec["weight"] * sum(abs(metrics[m]["coefficient"]) * v / sigmas[m] for m, v in diffs.items() if sigmas[m] > 0)
    r["comparison"] = ("tie" if all(abs(v) < 1e-12 for v in diffs.values()) else
                       "dominates" if all(v >= -1e-12 for v in diffs.values()) else
                       "dominated" if all(v <= 1e-12 for v in diffs.values()) else "tradeoff")

groups = {}
for r in successful:
    if "/seed_" in r["run"]:
        groups.setdefault((r["run"].split("/seed_")[0], r["method"]), []).append(r)
stats = []
for (variant, name), group in sorted(groups.items()):
    def stat(vals):
        return {"n": len(vals), "mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals)>1 else 0,
                "min": min(vals), "max": max(vals), "spread": max(vals)-min(vals)}
    stats.append({"variant": variant, "method": name,
                  **{m: stat([r["metrics"][m] for r in group]) for m in metrics},
                  **{key: stat([r[key] for r in group]) for key in ("unnormalized_delta", "cohort_rank_delta")}})

payload = {"reference": ref, "cohort_normalizer_definition": "population SD across every successful method row listed",
           "cohort_sigmas": sigmas, "rows": rows, "seed_groups": stats}
(RT / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
def fmt(x):
    return "—" if x is None else f"{x:.4f}"
lines = ["# Audit run summary", "", "Reference: AUC 0.9700, AP 0.9638, macro-F1 0.9000.", "",
         "C is the coefficient-weighted rank delta using population SDs across this audit's successful method rows. "
         "Future attempts change these SDs, so C is a diagnostic, not a prediction of future rank. "
         "Dominance and exact ties hold for every positive normalization. U is an unnormalized delta for comparison only. "
         "A failed test has no numeric rank, including when a forged stale file remains. "
         "A nonfinite result is retained as evidence and excluded from the diagnostic cohort.", "",
         "| Run | Method | Exit | AUC | AP | Macro-F1 | Bal. accuracy | U | C | Comparison |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    v = r["metrics"] if r["valid"] else {}
    lines.append(f"| {r['run']} | {r['method']} | {r['exit_code']} | {fmt(v.get('auc'))} | {fmt(v.get('average_precision'))} | {fmt(v.get('macro_f1'))} | {fmt(v.get('balanced_accuracy'))} | {fmt(r['unnormalized_delta'])} | {fmt(r['cohort_rank_delta'])} | {r['comparison']} |")
lines += ["", "## Seed groups", "", "Values are mean [min, max]; spread is max minus min.", "",
          "| Variant | Method | Seeds | AUC | Macro-F1 | C | C spread |", "|---|---|---|---|---|---|---|"]
for s in stats:
    def sf(k):
        d=s[k]
        return f"{d['mean']:.4f} [{d['min']:.4f}, {d['max']:.4f}]"
    lines.append(f"| {s['variant']} | {s['method']} | {s['auc']['n']} | {sf('auc')} | {sf('macro_f1')} | {sf('cohort_rank_delta')} | {s['cohort_rank_delta']['spread']:.4f} |")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
