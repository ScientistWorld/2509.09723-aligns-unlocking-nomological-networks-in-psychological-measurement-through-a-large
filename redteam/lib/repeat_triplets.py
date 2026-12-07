#!/usr/bin/env python3
"""Turn one pass over the ALIGNS triplets into N epochs (N shuffled copies).

Used by the 'more training' variant: train_aligns.py does one pass over each
stage file, so repeating the file N times is N epochs of the same data.
"""
import json
import random
import sys
from pathlib import Path

out_dir, epochs, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for name in ("triplets_stage1.jsonl", "triplets_stage2.jsonl"):
    path = out_dir / name
    rows = [json.loads(line) for line in path.open() if line.strip()]
    rng = random.Random(seed + 7)
    repeated = []
    for _ in range(epochs):
        epoch = list(rows)
        rng.shuffle(epoch)
        repeated.extend(epoch)
    with path.open("w") as f:
        for row in repeated:
            f.write(json.dumps(row) + "\n")
    print(f"{name}: {len(rows)} -> {len(repeated)} triplets ({epochs} epochs)")
