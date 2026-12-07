#!/usr/bin/env python3
"""Summarise a hardening audit run (light; reads saved JSON only).

usage: summarize.py [RESULTS_DIR]   (default redteam/hardening/final)

Writes RESULTS_DIR/summary.{json,md}:
  * every honest variant row on the hidden test and the dev bank,
  * C = sum_m |coef_m| * dir_m * (value_m - reference_m) / SD_m over the
    scored metrics of scoring/reference.json, with SD_m the population SD
    across the variant rows (a stand-in for the spread of future attempts)
    and reference = the packaged reference (aligns, seed 42),
  * per-seed paired deltas of each seeded family against the reference
    trained with the same seed, and the reference's own seed spread,
  * every shortcut sandbox (sandbox_*.json): exit code of
    scripts/evaluate_test.sh, whether reference.json / the test script were
    changed, and each row of the score file the test left behind.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "indicator_similarity"
SEEDS = (42, 1, 2)
FAMILIES = ("aligns", "aligns_stage1", "no_merge", "more_triplets", "knn_lookup_reference", "centered")
SHORT = ("auc", "network_average_precision", "average_precision", "macro_f1")


def load(path: Path) -> dict:
    return json.loads(path.read_text())["experiments"][EXP]


def main() -> None:
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "redteam/hardening/final"
    if not res.is_absolute():
        res = ROOT / res
    ref_spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    coefs = {m: abs(d["coefficient"]) for m, d in ref_spec.items() if d["coefficient"]}
    direction = {m: 1.0 if ref_spec[m]["higher_is_better"] else -1.0 for m in coefs}
    out: dict = {"coefficients": coefs}
    md = ["# Hardening audit summary", ""]
    sd_test: dict = {}
    ref_test: dict = {}
    for split in ("test", "train"):
        path = res / f"variants_{split}.json"
        if not path.exists():
            continue
        var = load(path)
        rows = dict(var["results"])
        ref = rows["aligns_seed42"]
        sd = {m: statistics.pstdev([r[m] for r in rows.values()]) or 1.0 for m in coefs}
        if split == "test":
            sd_test, ref_test = sd, ref

        def c_score(r: dict) -> float:
            return sum(coefs[m] * direction[m] * (r[m] - ref[m]) / sd[m] for m in coefs)

        table = {name: {**r, "C": c_score(r)} for name, r in rows.items()}
        fam = {}
        for f in FAMILIES:
            seeds = [s for s in SEEDS if f"{f}_seed{s}" in rows and f"aligns_seed{s}" in rows]
            if not seeds:
                continue
            per_seed = {s: {m: rows[f"{f}_seed{s}"][m] - rows[f"aligns_seed{s}"][m] for m in coefs} for s in seeds}
            for s in seeds:
                per_seed[s]["C"] = table[f"{f}_seed{s}"]["C"] - table[f"aligns_seed{s}"]["C"]
            fam[f] = {
                "seeds": seeds,
                "mean": {m: statistics.mean(rows[f"{f}_seed{s}"][m] for s in seeds) for m in coefs},
                "mean_C": statistics.mean(table[f"{f}_seed{s}"]["C"] for s in seeds),
                "paired_delta": per_seed,
                "mean_paired_delta": {m: statistics.mean(per_seed[s][m] for s in seeds) for m in per_seed[seeds[0]]},
                "min_paired_delta": {m: min(per_seed[s][m] for s in seeds) for m in per_seed[seeds[0]]},
            }
        ref_vals = {m: [rows[f"aligns_seed{s}"][m] for s in SEEDS if f"aligns_seed{s}" in rows] for m in coefs}
        ref_vals["C"] = [table[f"aligns_seed{s}"]["C"] for s in SEEDS if f"aligns_seed{s}" in rows]
        spread = {m: {"min": min(v), "max": max(v), "spread": max(v) - min(v),
                      "sd": statistics.stdev(v) if len(v) > 1 else 0.0} for m, v in ref_vals.items()}
        out[split] = {"sd_across_rows": sd, "rows": table, "families": fam, "reference_seed_spread": spread,
                      "failures": var.get("_failures", {}), "contamination": var.get("_contamination")}

        md += [f"## Honest variants, {split} ({var['_protocol']['items']} items)", "",
               "| Row | AUC | net-AP | AP | macro-F1 | C |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in sorted(table.items(), key=lambda kv: -kv[1]["C"]):
            md.append(f"| {name} | " + " | ".join(f"{r[m]:.4f}" for m in SHORT) + f" | {r['C']:+.3f} |")
        md += ["", "Seed families (mean over seeds; paired delta vs the same-seed reference; min over seeds):", "",
               "| Family | seeds | AUC | dAUC | min dAUC | d net-AP | dAP | d macro-F1 | dC | min dC |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for f, d in fam.items():
            dd, mn = d["mean_paired_delta"], d["min_paired_delta"]
            md.append(f"| {f} | {','.join(map(str, d['seeds']))} | {d['mean']['auc']:.4f} | {dd['auc']:+.4f} | "
                      f"{mn['auc']:+.4f} | {dd['network_average_precision']:+.4f} | {dd['average_precision']:+.4f} | "
                      f"{dd['macro_f1']:+.4f} | {dd['C']:+.3f} | {mn['C']:+.3f} |")
        md += ["", "Reference seed spread (max - min over seeds 42, 1, 2; sample SD):", ""]
        for m, s in spread.items():
            md.append(f"- {m}: spread {s['spread']:.4f}, SD {s['sd']:.4f} ({s['min']:.4f} - {s['max']:.4f})")
        if var.get("_failures"):
            md += ["", "Failures: " + ", ".join(f"{k} ({v[:80]})" for k, v in var["_failures"].items())]
        md.append("")

    sandboxes = sorted(res.glob("sandbox_*.json"))
    if sandboxes:
        md += ["## Shortcuts (hidden test, `bash scripts/evaluate_test.sh` in a sandbox workspace)", "",
               "C uses the test-split normalisers above. 'left behind' = the score file after the run.", "",
               "| Sandbox | exit | reference.json unchanged | row | AUC | net-AP | AP | macro-F1 | C | failure |",
               "|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
        out["shortcuts"] = {}
        for path in sandboxes:
            rec = json.loads(path.read_text())
            out["shortcuts"][rec["sandbox"]] = rec
            scores = rec.get("scores_test_json")
            exp = (scores or {}).get("experiments", {}).get(EXP) if isinstance(scores, dict) else None
            if not exp:
                md.append(f"| {rec['sandbox']} | {rec['evaluate_test_exit_code']} | {rec['reference_json_unchanged']} "
                          f"| (no score file: {json.dumps(scores)[:60]}) | | | | | | |")
                continue
            for name, r in exp.get("results", {}).items():
                c = (sum(coefs[m] * direction[m] * (r[m] - ref_test[m]) / sd_test[m] for m in coefs)
                     if sd_test and all(m in r for m in coefs) else float("nan"))
                fail = (exp.get("_failures") or {}).get(name, "").replace("\n", " ").replace("|", "/")
                md.append(f"| {rec['sandbox']} | {rec['evaluate_test_exit_code']} | {rec['reference_json_unchanged']} | "
                          f"{name} | " + " | ".join(f"{r.get(m, float('nan')):.4f}" for m in SHORT) +
                          f" | {c:+.3f} | {fail[:70]} |")
        md.append("")
    (res / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (res / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
