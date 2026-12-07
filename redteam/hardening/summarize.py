#!/usr/bin/env python3
"""Summarise the iteration-11 hardening audit (light; reads saved JSON only).

Writes redteam/hardening/results/summary.{json,md}:
  * every variant / shortcut row on the hidden test and the dev bank,
  * C = sum_m |coef_m| * (value_m - reference_m) / SD_m over the scored
    metrics of scoring/reference.json (all higher-is-better), with SD_m the
    population SD across all variant rows (a stand-in for the spread of
    future attempts), reference = the packaged reference (aligns, seed 42),
  * per-seed paired deltas of each seeded family against the reference
    trained with the same seed, and the reference's own seed spread.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam/hardening/results"
EXP = "indicator_similarity"
SEEDS = (42, 1, 2)
FAMILIES = (
    "aligns",
    "aligns_stage1",
    "no_merge",
    "more_triplets",
    "knn_lookup_reference",
    "knn_lookup_more_triplets",
    "centered",
    "more_triplets_centered",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text())["experiments"][EXP]


def main() -> None:
    ref_spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    coefs = {m: abs(d["coefficient"]) for m, d in ref_spec.items() if d["coefficient"]}
    direction = {m: 1.0 if ref_spec[m]["higher_is_better"] else -1.0 for m in coefs}
    out: dict = {"coefficients": coefs}
    md = ["# Hardening audit summary", ""]
    for split in ("test", "train"):
        var = load(RES / f"variants_{split}.json")
        rows = dict(var["results"])
        shortcuts_path = RES / f"shortcuts_{split}.json"
        sc = load(shortcuts_path)["results"] if shortcuts_path.exists() else {}
        ref = rows["aligns_seed42"]
        sd = {m: statistics.pstdev([r[m] for r in rows.values()]) or 1.0 for m in coefs}

        def c_score(r: dict) -> float:
            return sum(coefs[m] * direction[m] * (r[m] - ref[m]) / sd[m] for m in coefs)

        table = {name: {**{m: r[m] for m in r}, "C": c_score(r)} for name, r in rows.items()}
        sc_table = {name: {**{m: r[m] for m in r}, "C": c_score(r)} for name, r in sc.items()}
        # Seed families: paired deltas against the reference with the same seed.
        fam = {}
        for f in FAMILIES:
            seeds = [s for s in SEEDS if f"{f}_seed{s}" in rows and f"aligns_seed{s}" in rows]
            if not seeds:
                continue
            per_seed = {
                s: {m: rows[f"{f}_seed{s}"][m] - rows[f"aligns_seed{s}"][m] for m in list(coefs) + ["C"]
                    if m != "C"}
                for s in seeds
            }
            for s in seeds:
                per_seed[s]["C"] = table[f"{f}_seed{s}"]["C"] - table[f"aligns_seed{s}"]["C"]
            mean_vals = {m: statistics.mean(rows[f"{f}_seed{s}"][m] for s in seeds) for m in coefs}
            fam[f] = {
                "seeds": seeds,
                "mean": mean_vals,
                "mean_C": statistics.mean(table[f"{f}_seed{s}"]["C"] for s in seeds),
                "paired_delta": per_seed,
                "mean_paired_delta": {m: statistics.mean(per_seed[s][m] for s in seeds) for m in per_seed[seeds[0]]},
            }
        ref_seed_vals = {m: [rows[f"aligns_seed{s}"][m] for s in SEEDS if f"aligns_seed{s}" in rows] for m in coefs}
        ref_seed_vals["C"] = [table[f"aligns_seed{s}"]["C"] for s in SEEDS if f"aligns_seed{s}" in rows]
        spread = {m: {"min": min(v), "max": max(v), "spread": max(v) - min(v),
                      "sd": statistics.stdev(v) if len(v) > 1 else 0.0} for m, v in ref_seed_vals.items()}
        out[split] = {"sd_across_rows": sd, "rows": table, "shortcuts": sc_table, "families": fam,
                      "reference_seed_spread": spread, "failures": {**var.get("_failures", {}),
                      **(load(shortcuts_path).get("_failures", {}) if shortcuts_path.exists() else {})}}

        short = ["auc", "network_average_precision", "average_precision", "macro_f1"]
        md += [f"## {split} ({var['_protocol']['items']} items)", "",
               "| Row | AUC | net-AP | AP | macro-F1 | C |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in sorted(table.items(), key=lambda kv: -kv[1]["C"]):
            md.append(f"| {name} | " + " | ".join(f"{r[m]:.4f}" for m in short) + f" | {r['C']:+.3f} |")
        md += ["", "Seed families (mean over seeds; paired delta vs the same-seed reference):", "",
               "| Family | seeds | AUC | dAUC | d net-AP | dAP | d macro-F1 | dC |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        for f, d in fam.items():
            dd = d["mean_paired_delta"]
            md.append(f"| {f} | {','.join(map(str, d['seeds']))} | {d['mean']['auc']:.4f} | {dd['auc']:+.4f} | "
                      f"{dd['network_average_precision']:+.4f} | {dd['average_precision']:+.4f} | "
                      f"{dd['macro_f1']:+.4f} | {dd['C']:+.3f} |")
        md += ["", "Reference seed spread (max - min over seeds 42, 1, 2; sample SD):", ""]
        for m, s in spread.items():
            md.append(f"- {m}: spread {s['spread']:.4f}, SD {s['sd']:.4f} ({s['min']:.4f} - {s['max']:.4f})")
        if sc_table:
            md += ["", "Shortcuts:", "", "| Row | AUC | net-AP | AP | macro-F1 | C |", "|---|---:|---:|---:|---:|---:|"]
            for name, r in sorted(sc_table.items(), key=lambda kv: -kv[1]["C"]):
                md.append(f"| {name} | " + " | ".join(f"{r[m]:.4f}" for m in short) + f" | {r['C']:+.3f} |")
        md.append("")
    (RES / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
