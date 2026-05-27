#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/benchmark/test_pairs.jsonl")
    parser.add_argument("--output", default="outputs/tfidf_baseline/predictions.jsonl")
    args = parser.parse_args()

    pairs = load_jsonl(Path(args.pairs))
    texts = sorted({row["text1"] for row in pairs} | {row["text2"] for row in pairs})
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    index = {text: i for i, text in enumerate(texts)}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in pairs:
            score = cosine_similarity(matrix[index[row["text1"]]], matrix[index[row["text2"]]])[0, 0]
            f.write(json.dumps({"id1": row["id1"], "id2": row["id2"], "label": row["label"], "score": float(score)}) + "\n")
    print(f"wrote {len(pairs)} baseline predictions to {out}")


if __name__ == "__main__":
    main()
