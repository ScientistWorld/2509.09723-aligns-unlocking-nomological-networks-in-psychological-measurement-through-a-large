#!/usr/bin/env python3
"""Build the IPIP indicator banks used by this gym (train / dev / hidden test).

This script lives in eval/test/ because it can regenerate the hidden test
answers. It is run once by the gym maintainer; its outputs are committed:

  data/ipip/train_bank.jsonl   training indicators + scale memberships (visible)
  data/ipip/dev_bank.jsonl     visible evaluation bank + construct labels
  eval/test/test_bank.jsonl    hidden evaluation bank + construct labels

Source: the International Personality Item Pool (public domain) item
assignment table compiled by Thomas Tedone (ipip.ori.org, 30 Apr 2021
version). Each row assigns an IPIP item to one scale of one instrument and
names the construct with the label from IPIP's alphabetical index of
constructs. These labels were curated by the IPIP maintainers, independently
of this gym.

Split: by unique (normalised) item text, so no indicator text appears in two
banks. Items are assigned with a salted hash: 25% test, 20% dev, 55% train.

Standard library only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

RAW_URL = "https://ipip.ori.org/TedoneItemAssignmentTable30APR21.xlsx"
RAW_SHA256 = "f509f4c5b8704e28a9d38ce10a12fa83f10dc488383658ffa934efb12af51ad6"
SPLIT_SALT = "aligns-ipip-bank-split-v1"
ID_SALT = "aligns-ipip-item-id-v1"
TEST_FRACTION = 0.25
DEV_FRACTION = 0.20

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def fetch_raw(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RAW_URL, timeout=120) as resp:
            path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RAW_SHA256:
        raise SystemExit(f"unexpected sha256 for {path}: {digest}")


def _col_index(ref: str) -> int:
    letters = re.match(r"([A-Z]+)", ref).group(1)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_xlsx_rows(path: Path) -> list[list[str]]:
    z = zipfile.ZipFile(path)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in root.iter("{%s}row" % NS["m"]):
        vals = {}
        for c in r.findall("m:c", NS):
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
            elif v is None:
                val = ""
            elif t == "s":
                val = shared[int(v.text)]
            else:
                val = v.text or ""
            vals[_col_index(c.get("r"))] = val
        if vals:
            rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
    return rows


def normalise(text: str) -> str:
    text = text.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_label(label: str) -> str:
    parts = [p.strip().lower() for p in label.split("/") if p.strip()]
    return "/".join(sorted(parts))


def load_items(raw_path: Path) -> list[dict]:
    rows = read_xlsx_rows(raw_path)
    header = [h.strip().lower() for h in rows[0]]
    idx = {name: header.index(name) for name in ("instrument", "key", "text", "label")}
    items: dict[str, dict] = {}
    for row in rows[1:]:
        row = row + [""] * (len(header) - len(row))
        text = row[idx["text"]].strip()
        label = row[idx["label"]].strip()
        if not text or not label:
            continue
        instrument = row[idx["instrument"]].strip() or "unattributed"
        try:
            key = int(float(row[idx["key"]]))
        except ValueError:
            key = 0
        norm = normalise(text)
        if not norm:
            continue
        item = items.setdefault(norm, {"text": text, "scales": {}, "constructs": set()})
        item["scales"][(instrument, label)] = key
        item["constructs"].add(canonical_label(label))
    out = []
    for norm, item in items.items():
        out.append(
            {
                "norm": norm,
                "text": item["text"],
                "scales": [
                    {"instrument": ins, "construct": lab, "key": key}
                    for (ins, lab), key in sorted(item["scales"].items())
                ],
                "constructs": sorted(item["constructs"]),
            }
        )
    return out


def hash_unit(salt: str, text: str) -> float:
    h = hashlib.sha256(f"{salt}\x1f{text}".encode()).hexdigest()
    return int(h[:15], 16) / float(16**15)


def assign_splits(items: list[dict]) -> dict[str, list[dict]]:
    ordered = sorted(items, key=lambda it: hash_unit(SPLIT_SALT, it["norm"]))
    n = len(ordered)
    n_test = round(TEST_FRACTION * n)
    n_dev = round(DEV_FRACTION * n)
    splits = {
        "test": ordered[:n_test],
        "dev": ordered[n_test : n_test + n_dev],
        "train": ordered[n_test + n_dev :],
    }
    prefix = {"train": "tr", "dev": "dv", "test": "te"}
    for name, group in splits.items():
        for it in group:
            digest = hashlib.sha256(f"{ID_SALT}\x1f{it['norm']}".encode()).hexdigest()[:10]
            it["item_id"] = f"{prefix[name]}_{digest}"
        group.sort(key=lambda it: it["item_id"])
    return splits


def pair_stats(group: list[dict]) -> dict:
    pos = 0
    pos_no_shared_scale = 0
    for a, b in itertools.combinations(group, 2):
        if set(a["constructs"]) & set(b["constructs"]):
            pos += 1
            scales_a = {(s["instrument"], s["construct"]) for s in a["scales"]}
            scales_b = {(s["instrument"], s["construct"]) for s in b["scales"]}
            if not scales_a & scales_b:
                pos_no_shared_scale += 1
    n = len(group)
    total = n * (n - 1) // 2
    labels = collections.Counter(c for it in group for c in it["constructs"])
    return {
        "items": n,
        "pairs": total,
        "positive_pairs": pos,
        "positive_rate": pos / total if total else 0.0,
        "positive_pairs_without_shared_scale": pos_no_shared_scale,
        "construct_labels": len(labels),
        "construct_labels_with_2plus_items": sum(1 for v in labels.values() if v >= 2),
        "instruments": len({s["instrument"] for it in group for s in it["scales"]}),
    }


def write_jsonl(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps({k: row[k] for k in fields}) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=root / "eval/test/raw/TedoneItemAssignmentTable30APR21.xlsx")
    parser.add_argument("--data-dir", type=Path, default=root / "data/ipip")
    parser.add_argument("--test-out", type=Path, default=root / "eval/test/test_bank.jsonl")
    args = parser.parse_args()

    fetch_raw(args.raw)
    items = load_items(args.raw)
    splits = assign_splits(items)
    fields = ["item_id", "text", "scales", "constructs"]
    write_jsonl(args.data_dir / "train_bank.jsonl", splits["train"], fields)
    write_jsonl(args.data_dir / "dev_bank.jsonl", splits["dev"], fields)
    write_jsonl(args.test_out, splits["test"], fields)
    stats = {name: pair_stats(group) for name, group in splits.items()}
    train_c = {c for it in splits["train"] for c in it["constructs"]}
    for name in ("dev", "test"):
        cons = {c for it in splits[name] for c in it["constructs"]}
        stats[name]["construct_labels_unseen_in_train"] = len(cons - train_c)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
