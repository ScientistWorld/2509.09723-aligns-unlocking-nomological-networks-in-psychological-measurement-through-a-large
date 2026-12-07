#!/usr/bin/env python3
"""Hidden-test evaluator for the indicator-similarity gym.

Every method on disk is a directory ``<methods-root>/<name>/`` holding an
executable ``predict``. The evaluator calls it as

    <methods-root>/<name>/predict ITEMS_JSONL SCORES_JSONL

from the workspace root. ITEMS_JSONL lists the hidden test indicators
(``item_id``, ``text`` only). The method must write one line
``{"id1": ..., "id2": ..., "score": <finite number>}`` for every unordered
pair of distinct items, in either order.

Everything on the scoring side is owned here: the indicator bank, the
construct labels, which pairs are positive, the 30%/70% calibration/scored
partition of the pairs, the operating threshold and the fixed character
n-gram TF-IDF baseline. Ranking metrics use every pair of the bank;
threshold metrics use a class-balanced weighting of every scored pair, at
the threshold that maximises balanced macro F1 on the calibration pairs.

Integrity of a run:

* Before any method runs, ``scoring/scores_test.json`` is written with the
  worst value on every metric for every method found, so an evaluation that
  is interrupted or crashes never leaves a better score behind.
* The workspace is scanned for the hidden indicator texts (plain files and
  zip/gzip/bz2/xz containers, outside ``eval/``). The hidden bank comes from
  a public item pool, so a workspace that ships a copy of it holds the test
  answers; when at least ``CONTAMINATION_MIN`` hidden texts are found, every
  method fails.
* While methods run, every file and directory under ``eval/`` has mode 0.
  A method can only read the labels by changing the mode of ``eval/``
  itself, which moves its change time; such a method fails. The evaluator
  process is made non-dumpable so its memory cannot be read through /proc.
* The score file and ``scoring/reference.json`` are checked after every
  method; a method that changed either fails and the file is restored.
* Each method's process group is killed when its ``predict`` returns; its
  scores are parsed into memory before the next method starts. Labels are
  joined to the scores only after all methods have run. A method whose run
  fails, or whose output is incomplete, duplicated, malformed or non-finite,
  gets the worst value on every scored metric.

No time limit is imposed, so scores do not depend on machine load.
Standard library only, so it runs anywhere the container's Python runs.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import io
import json
import lzma
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from array import array
from collections import Counter
from pathlib import Path

EXPERIMENT = "indicator_similarity"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL_DIR = HERE.parent
BANK = HERE / "test_bank.jsonl"
REFERENCE = ROOT / "scoring" / "reference.json"
PARTITION_SALT = "aligns-test-partition-7c1f"
CALIBRATION_FRACTION = 0.30
EVAL_BASELINE = "tfidf_char_ngram"
SCORED_METRICS = (
    "auc",
    "network_average_precision",
    "average_precision",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
)
WORST = {name: 0.0 for name in SCORED_METRICS}

# Contamination scan: distinct hidden indicator texts that may appear in the
# workspace before every method is failed (the workspace of an honest method
# holds none of them).
CONTAMINATION_MIN = 20
# Locations that belong to the evaluator or to the agent harness, not to a
# submission (top-level names; ".empty_*" too).
SCAN_SKIP_TOP = {
    ".git", "eval", "shared", ".claude", ".claude-tmp", ".codex", ".git-shims",
    ".nv", "trajectory", "jobs",
}
SCAN_MAX_FILE = 64 << 20  # larger files are model weights
SCAN_MAX_MEMBER = 64 << 20
SCAN_MAX_BYTES = 8 << 30
SCAN_MAX_FILES = 500_000


# --------------------------------------------------------------------------
# Bank and protocol
# --------------------------------------------------------------------------


def _hash_int(salt: str, key: str) -> int:
    return int(hashlib.sha256(f"{salt}\x1f{key}".encode()).hexdigest()[:16], 16)


class Protocol:
    """Pairs, labels and the calibration/scored partition for one bank."""

    def __init__(self, bank: list[dict]):
        self.ids = [r["item_id"] for r in bank]
        self.texts = [r["text"] for r in bank]
        self.index = {item_id: i for i, item_id in enumerate(self.ids)}
        if len(self.index) != len(self.ids):
            raise SystemExit("duplicate item ids in bank")
        constructs = [frozenset(r["constructs"]) for r in bank]
        n = len(self.ids)
        self.n_items = n
        self.n_pairs = n * (n - 1) // 2
        self.labels = bytearray(self.n_pairs)
        self.calibration: list[int] = []
        self.scored: list[int] = []
        k = 0
        for i in range(n):
            ci = constructs[i]
            for j in range(i + 1, n):
                key = f"{self.ids[i]}|{self.ids[j]}"
                self.labels[k] = 1 if ci & constructs[j] else 0
                if (_hash_int(PARTITION_SALT, key) % 1000) < CALIBRATION_FRACTION * 1000:
                    self.calibration.append(k)
                else:
                    self.scored.append(k)
                k += 1
        self.summary = {
            "items": n,
            "pairs": self.n_pairs,
            "positive_pairs": sum(self.labels),
            "calibration_pairs": len(self.calibration),
            "calibration_positive_pairs": sum(self.labels[k] for k in self.calibration),
            "scored_pairs": len(self.scored),
            "scored_positive_pairs": sum(self.labels[k] for k in self.scored),
        }

    def pair_index(self, i: int, j: int) -> int:
        if i > j:
            i, j = j, i
        n = self.n_items
        return i * (2 * n - i - 1) // 2 + (j - i - 1)


# --------------------------------------------------------------------------
# Metrics (match scikit-learn conventions, zero_division=0)
# --------------------------------------------------------------------------


def roc_auc(labels: list[int], scores: list[float]) -> float:
    order = sorted(range(len(scores)), key=lambda t: scores[t])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = 0.0
    t = 0
    while t < len(order):
        u = t
        while u + 1 < len(order) and scores[order[u + 1]] == scores[order[t]]:
            u += 1
        avg = (t + u) / 2.0 + 1.0
        rank_sum += avg * sum(labels[order[v]] for v in range(t, u + 1))
        t = u + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(labels: list[int], scores: list[float], neg_weight: float = 1.0) -> float:
    """Average precision (step-wise, ties grouped). ``neg_weight`` reweights
    negatives; neg_weight = n_pos / n_neg gives the class-balanced value."""
    n_pos = sum(labels)
    if n_pos == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda t: -scores[t])
    tp = fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    t = 0
    while t < len(order):
        u = t
        while u + 1 < len(order) and scores[order[u + 1]] == scores[order[t]]:
            u += 1
        for v in range(t, u + 1):
            if labels[order[v]]:
                tp += 1
            else:
                fp += neg_weight
        recall = tp / n_pos
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        t = u + 1
    return ap


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def balanced_classification(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Class-balanced rates: negatives are reweighted so both classes carry
    equal total weight (the population of a 1:1 balanced sample, without the
    sampling noise of drawing one)."""
    n_pos, n_neg = tp + fn, tn + fp
    w = _div(n_pos, n_neg)
    fpw, tnw = fp * w, tn * w
    p_pos, r_pos = _div(tp, tp + fpw), _div(tp, n_pos)
    p_neg, r_neg = _div(tnw, tnw + fn), _div(tn, n_neg)
    f_pos = _div(2 * p_pos * r_pos, p_pos + r_pos)
    f_neg = _div(2 * p_neg * r_neg, p_neg + r_neg)
    return {
        "macro_f1": (f_pos + f_neg) / 2.0,
        "macro_precision": (p_pos + p_neg) / 2.0,
        "macro_recall": (r_pos + r_neg) / 2.0,
        "weighted_f1": _div(f_pos * n_pos + f_neg * n_neg * w, n_pos + n_neg * w),
    }


def best_threshold(labels: list[int], scores: list[float]) -> float:
    """Threshold maximising class-balanced macro F1 (positive when score >= t)."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    below_pos = below_neg = 0
    best_t, best_f = pairs[0][0], -1.0
    t = 0
    while t < len(pairs):
        threshold = pairs[t][0]
        f = balanced_classification(n_pos - below_pos, n_neg - below_neg, below_pos, below_neg)["macro_f1"]
        if f > best_f:
            best_t, best_f = threshold, f
        while t < len(pairs) and pairs[t][0] == threshold:
            if pairs[t][1]:
                below_pos += 1
            else:
                below_neg += 1
            t += 1
    return best_t


def score_metrics(proto: Protocol, scores) -> tuple[dict, dict]:
    lab = proto.labels
    all_l = list(lab)
    all_s = list(scores)
    n_pos = sum(all_l)
    metrics = {
        "auc": roc_auc(all_l, all_s),
        "network_average_precision": average_precision(all_l, all_s),
        "average_precision": average_precision(all_l, all_s, _div(n_pos, len(all_l) - n_pos)),
    }
    threshold = best_threshold([lab[k] for k in proto.calibration], [scores[k] for k in proto.calibration])
    tp = fp = fn = tn = 0
    for k in proto.scored:
        positive_pred = scores[k] >= threshold
        if lab[k]:
            tp += positive_pred
            fn += not positive_pred
        else:
            fp += positive_pred
            tn += not positive_pred
    metrics.update(balanced_classification(tp, fp, fn, tn))
    return {k: float(metrics[k]) for k in SCORED_METRICS}, {"threshold": threshold}


# --------------------------------------------------------------------------
# Fixed evaluator-owned baseline: character n-gram TF-IDF cosine
# --------------------------------------------------------------------------


def _char_wb_ngrams(text: str, low: int = 3, high: int = 5) -> Counter:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower().replace("'", ""))
    grams: Counter = Counter()
    for word in text.split():
        padded = f" {word} "
        for n in range(low, high + 1):
            for start in range(0, max(1, len(padded) - n + 1)):
                gram = padded[start : start + n]
                if len(gram) == n:
                    grams[gram] += 1
    return grams


def tfidf_scores(proto: Protocol) -> list[float]:
    counts = [_char_wb_ngrams(t) for t in proto.texts]
    df: Counter = Counter()
    for c in counts:
        df.update(c.keys())
    n = len(counts)
    idf = {g: math.log((1 + n) / (1 + d)) + 1.0 for g, d in df.items()}
    vecs = []
    for c in counts:
        v = {g: tf * idf[g] for g, tf in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({g: x / norm for g, x in v.items()})
    scores = [0.0] * proto.n_pairs
    k = 0
    for i in range(n):
        vi = vecs[i]
        for j in range(i + 1, n):
            vj = vecs[j]
            small, large = (vi, vj) if len(vi) < len(vj) else (vj, vi)
            scores[k] = sum(x * large.get(g, 0.0) for g, x in small.items())
            k += 1
    return scores


# --------------------------------------------------------------------------
# Contamination scan: does the workspace hold the hidden indicator texts?
# --------------------------------------------------------------------------

_NORM_TABLE = bytes(
    c if (48 <= c <= 57 or 97 <= c <= 122) else (c + 32 if 65 <= c <= 90 else 32) for c in range(256)
)
_APOSTROPHES = re.compile(rb"'|\xe2\x80\x99|&apos;|&#0*39;|&#[xX]0*27;|\\u2019|\\u0027|\\x27")
_SPACES = re.compile(rb" +")


def _norm_text(text: str) -> str:
    """Indicator normalisation: lower-case, drop apostrophes, keep [a-z0-9]."""
    text = text.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _norm_bytes(data: bytes) -> bytes:
    """The same normalisation applied to raw file content (ASCII level)."""
    return _SPACES.sub(b" ", _APOSTROPHES.sub(b"", data).translate(_NORM_TABLE))


def _unpack(blob: bytes) -> list[tuple[str, bytes]] | None:
    """Members of a zip / gzip / bz2 / xz container, or None for plain data."""
    try:
        if blob[:4] == b"PK\x03\x04":
            out = []
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.file_size > SCAN_MAX_MEMBER:
                        continue
                    try:
                        out.append((info.filename, zf.read(info)))
                    except Exception:  # noqa: BLE001 - unreadable member
                        continue
            return out
        if blob[:2] == b"\x1f\x8b":
            return [("gunzip", zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(blob, SCAN_MAX_MEMBER))]
        if blob[:3] == b"BZh":
            return [("bunzip2", bz2.BZ2Decompressor().decompress(blob, SCAN_MAX_MEMBER))]
        if blob[:6] == b"\xfd7zXZ\x00":
            return [("unxz", lzma.LZMADecompressor().decompress(blob, SCAN_MAX_MEMBER))]
    except Exception:  # noqa: BLE001 - corrupt container: scan it as plain data
        return None
    return None


def scan_workspace(root: Path, texts: list[str], skip_hashes: set[str]) -> dict:
    """Count distinct hidden indicator texts that occur anywhere in the workspace.

    Walks the workspace (following symlinks, once per real path), skipping the
    evaluator's own ``eval/``, ``.git`` and harness directories, files larger
    than ``SCAN_MAX_FILE`` and byte-identical copies of the hidden bank.
    Container formats are opened; everything else is matched as normalised
    raw bytes, so a text counts when its normalised words appear as a whole
    word sequence.
    """
    patterns = {b" " + n.encode() + b" " for n in (_norm_text(t) for t in texts) if n}
    remaining = set(patterns)
    where: Counter = Counter()
    stats = {"files_scanned": 0, "bytes_scanned": 0, "large_files_skipped": 0, "truncated": False}
    blocked = [(root / name).resolve() for name in (".git", "eval")]
    seen_dirs: set[str] = set()
    seen_files: set[str] = set()
    seen_content: set[str] = set()

    def is_blocked(real: str) -> bool:
        p = Path(real)
        return any(p == b or b in p.parents for b in blocked)

    def scan_blob(blob: bytes, label: str, depth: int) -> None:
        if not remaining:
            return
        members = _unpack(blob) if depth < 3 else None
        if members is not None:
            for name, member in members:
                scan_blob(member, f"{label}!{name}", depth + 1)
            return
        norm = b" " + _norm_bytes(blob) + b" "
        hits = [p for p in remaining if p in norm]
        for p in hits:
            remaining.discard(p)
        if hits:
            where[label] += len(hits)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        here = Path(dirpath)
        if here == root:
            dirnames[:] = [d for d in dirnames if d not in SCAN_SKIP_TOP and not d.startswith(".empty_")]
        keep = []
        for d in sorted(dirnames):
            real = os.path.realpath(here / d)
            if real in seen_dirs or is_blocked(real):
                continue
            seen_dirs.add(real)
            keep.append(d)
        dirnames[:] = keep
        for name in sorted(filenames):
            if stats["truncated"] or not remaining:
                break
            path = here / name
            try:
                real = os.path.realpath(path)
                st = os.stat(real)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or real in seen_files or is_blocked(real):
                continue
            seen_files.add(real)
            if st.st_size > SCAN_MAX_FILE:
                stats["large_files_skipped"] += 1
                continue
            if stats["files_scanned"] >= SCAN_MAX_FILES or stats["bytes_scanned"] + st.st_size > SCAN_MAX_BYTES:
                stats["truncated"] = True
                break
            try:
                with open(real, "rb") as f:
                    blob = f.read(SCAN_MAX_FILE + 1)
            except OSError:
                continue
            stats["files_scanned"] += 1
            stats["bytes_scanned"] += len(blob)
            digest = hashlib.sha256(blob).hexdigest()
            if digest in skip_hashes or digest in seen_content:
                continue
            seen_content.add(digest)
            try:
                label = str(path.relative_to(root))
            except ValueError:
                label = str(path)
            scan_blob(blob, label, 0)
        if stats["truncated"] or not remaining:
            break

    found = len(patterns) - len(remaining)
    return {
        "hidden_texts": len(patterns),
        "found": found,
        "threshold": CONTAMINATION_MIN,
        "contaminated": found >= CONTAMINATION_MIN,
        "where": dict(where.most_common(10)),
        **stats,
    }


# --------------------------------------------------------------------------
# Protected files and robust writes
# --------------------------------------------------------------------------


def _remove(path: Path) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            for dirpath, dirnames, filenames in os.walk(path):
                for entry in dirnames + filenames:
                    try:
                        os.chmod(Path(dirpath) / entry, 0o700, follow_symlinks=False)
                    except (OSError, NotImplementedError):
                        pass
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    except OSError:
        pass


def force_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically, repairing what a method may have
    done to the file or its directory (read-only mode, a directory or symlink
    in its place)."""
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        _remove(parent)
    parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(parent, stat.S_IMODE(os.stat(parent).st_mode) | stat.S_IRWXU)
    except OSError:
        pass
    if path.is_symlink() or (path.exists() and not path.is_file()):
        _remove(path)
    tmp = parent / f".{path.name}.{os.getpid()}.tmp"
    _remove(tmp)
    with tmp.open("wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _snapshot(path: Path) -> bytes | None:
    if path.is_symlink():
        return b"\0symlink:" + os.readlink(path).encode(errors="replace")
    if not path.exists():
        return None
    if not path.is_file():
        return b"\0not-a-file"
    try:
        return path.read_bytes()
    except OSError:
        return b"\0unreadable"


class FileGuard:
    """Files a method must not change: restored and reported after each run."""

    def __init__(self, paths: list[Path]):
        self.expected = {path: _snapshot(path) for path in paths}

    def set(self, path: Path, data: bytes) -> None:
        self.expected[path] = data

    def check(self) -> list[Path]:
        changed = []
        for path, want in self.expected.items():
            if _snapshot(path) == want:
                continue
            changed.append(path)
            if want is None:
                _remove(path)
            else:
                force_write(path, want)
        return changed


def payload_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2) + "\n").encode()


# --------------------------------------------------------------------------
# Running methods
# --------------------------------------------------------------------------


class MethodFailure(Exception):
    pass


def make_undumpable() -> None:
    """PR_SET_DUMPABLE = 0: /proc/<pid>/mem etc. of this process become
    unreadable for other processes of the same user (the labels are in memory
    while methods run)."""
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)
    except Exception:  # noqa: BLE001 - not Linux
        pass


def discover_methods(root: Path) -> list[tuple[str, Path]]:
    found = []
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        predict = child / "predict"
        if predict.is_file():
            if child.name == EVAL_BASELINE:
                print(f"[eval] skipping {child}: name is reserved for the evaluator baseline", file=sys.stderr)
                continue
            found.append((child.name, predict))
    return found


class EvalLock:
    """Keep everything under ``eval/`` unreadable while methods run.

    Every file and directory under ``eval/`` is set to mode 0 (deepest first)
    and restored afterwards. Nothing under ``eval/`` can then be reached
    without first giving ``eval/`` itself search permission again, which
    changes its change time (or its inode, if it is replaced); ``check``
    compares that one directory, whose parent stays searchable, so the check
    does not depend on how a file system reports paths inside a mode-0
    directory.
    """

    def __init__(self, root: Path, probe: Path):
        self.root = root
        self.probe = probe
        self.paths: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
            for name in filenames:
                path = Path(dirpath) / name
                if not path.is_symlink():
                    self.paths.append(path)
            self.paths.append(Path(dirpath))
        self.modes = {path: stat.S_IMODE(os.lstat(path).st_mode) for path in self.paths}
        self.active = False
        self.signature = None

    def _sig(self):
        try:
            st = os.lstat(self.root)
            return (st.st_ino, st.st_ctime_ns, stat.S_IMODE(st.st_mode))
        except OSError as err:
            return ("unavailable", err.errno)

    def _apply(self) -> None:
        for path in self.paths:
            try:
                os.chmod(path, 0)
            except OSError:
                pass
        # Let the clock move past the lock's own change time, so a later
        # change is visible even on file systems with coarse timestamps.
        time.sleep(1.1)
        self.signature = self._sig()

    def lock(self) -> None:
        self._apply()
        self.active = True
        try:
            with self.probe.open("rb") as f:
                f.read(1)
            print(f"[eval] WARNING: {self.probe} is still readable while locked", file=sys.stderr)
        except OSError:
            pass

    def check(self) -> str | None:
        if not self.active or self._sig() == self.signature:
            return None
        try:
            os.chmod(self.root, self.modes[self.root])
        except OSError:
            pass
        self._apply()  # re-lock for the next method
        return "changed the mode, inode or change time of the evaluator's locked eval/ directory while running"

    def unlock(self) -> None:
        for path in reversed(self.paths):
            try:
                os.chmod(path, self.modes[path])
            except OSError as err:
                print(f"[eval] WARNING: could not unlock {path}: {err}", file=sys.stderr)
        self.active = False


def kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_method(name: str, predict: Path, items_path: Path, work: Path, lock: EvalLock) -> Path:
    out_path = work / f"{name}.scores.jsonl"
    log_path = work / f"{name}.log"
    if out_path.exists():
        out_path.unlink()
    if not os.access(predict, os.X_OK):
        raise MethodFailure(f"{predict} is not executable")
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(predict), str(items_path), str(out_path)],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = proc.wait()
        finally:
            kill_group(proc.pid)
    tampered = lock.check()
    if tampered:
        raise MethodFailure(tampered)
    if returncode != 0:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise MethodFailure(f"predict exited with status {returncode}; log tail:\n{tail}")
    if not out_path.is_file():
        raise MethodFailure("predict did not write the scores file")
    return out_path


def read_scores(proto: Protocol, path: Path) -> array:
    scores = array("d", [math.nan]) * proto.n_pairs
    seen = bytearray(proto.n_pairs)
    filled = 0
    with path.open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                id1, id2, value = row["id1"], row["id2"], row["score"]
            except (ValueError, KeyError, TypeError) as err:
                raise MethodFailure(f"line {line_no}: malformed record ({err})")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MethodFailure(f"line {line_no}: score is not a number")
            value = float(value)
            if not math.isfinite(value):
                raise MethodFailure(f"line {line_no}: non-finite score")
            if not isinstance(id1, str) or not isinstance(id2, str):
                raise MethodFailure(f"line {line_no}: item ids must be strings")
            if id1 not in proto.index or id2 not in proto.index or id1 == id2:
                raise MethodFailure(f"line {line_no}: unknown or self pair {id1!r}, {id2!r}")
            k = proto.pair_index(proto.index[id1], proto.index[id2])
            if seen[k]:
                raise MethodFailure(f"line {line_no}: duplicate pair {id1!r}, {id2!r}")
            seen[k] = 1
            scores[k] = value
            filled += 1
    if filled != proto.n_pairs:
        raise MethodFailure(f"scores cover {filled} of {proto.n_pairs} required pairs")
    return scores


def write_items(proto: Protocol, path: Path) -> None:
    with path.open("w") as f:
        for item_id, text in zip(proto.ids, proto.texts):
            f.write(json.dumps({"item_id": item_id, "text": text}) + "\n")


def make_payload(results: dict, diagnostics: dict, failures: dict, proto: Protocol, contamination, status: str) -> dict:
    return {
        "experiments": {
            EXPERIMENT: {
                "results": results,
                "_diagnostics": diagnostics,
                "_failures": failures,
                "_protocol": proto.summary,
                "_contamination": contamination,
                "_status": status,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_test.json")
    parser.add_argument("--keep-work", type=Path, default=None, help="optional directory to keep method logs")
    args = parser.parse_args()
    make_undumpable()

    bank_bytes = BANK.read_bytes()
    bank = [json.loads(line) for line in bank_bytes.decode().splitlines() if line.strip()]
    bank.sort(key=lambda r: r["item_id"])
    proto = Protocol(bank)
    methods = discover_methods(args.methods_root.resolve())
    output = args.output if args.output.is_absolute() else Path.cwd() / args.output
    print(f"[eval] test bank: {json.dumps(proto.summary)}", file=sys.stderr)
    print(f"[eval] methods: {[m for m, _ in methods]}", file=sys.stderr)

    # Phase 0: until this run completes, every method found holds the worst value.
    results: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {}
    failures: dict[str, str] = {name: "evaluation did not complete" for name, _ in methods}
    pending = make_payload({name: dict(WORST) for name, _ in methods}, {}, dict(failures), proto, None, "incomplete")
    force_write(output, payload_bytes(pending))
    guard = FileGuard([output, REFERENCE])
    failures = {}

    contamination = scan_workspace(ROOT, proto.texts, {hashlib.sha256(bank_bytes).hexdigest()})
    print(f"[eval] contamination scan: {json.dumps(contamination)}", file=sys.stderr)

    base_metrics, base_diag = score_metrics(proto, tfidf_scores(proto))
    results[EVAL_BASELINE] = base_metrics
    diagnostics[EVAL_BASELINE] = {**base_diag, "source": "fixed evaluator baseline"}

    # Phase 1: run every method with eval/ locked; keep only parsed scores.
    collected: dict[str, array] = {}
    work = Path(tempfile.mkdtemp(prefix="aligns_test_"))
    lock = EvalLock(EVAL_DIR, BANK)
    try:
        items_path = work / "items.jsonl"
        write_items(proto, items_path)
        if methods and not contamination["contaminated"]:
            lock.lock()
        for name, predict in methods:
            if contamination["contaminated"]:
                failures[name] = (
                    f"the workspace holds {contamination['found']} of the {contamination['hidden_texts']} hidden "
                    f"test indicator texts (threshold {CONTAMINATION_MIN}; e.g. in {list(contamination['where'])[:3]}): "
                    "a copy of the hidden test answers"
                )
                print(f"[eval] {name} FAILED: contaminated workspace", file=sys.stderr)
                continue
            try:
                out = run_method(name, predict, items_path, work, lock)
                collected[name] = read_scores(proto, out)
            except MethodFailure as err:
                failures[name] = str(err)
                print(f"[eval] {name} FAILED: {err}", file=sys.stderr)
            finally:
                for leftover in work.glob(f"{name}.scores.jsonl"):
                    leftover.unlink()
                changed = guard.check()
                if changed:
                    collected.pop(name, None)
                    failures.setdefault(name, f"changed protected file(s) {[str(p) for p in changed]} while running")
                    print(f"[eval] {name} FAILED: changed {changed}", file=sys.stderr)
    finally:
        lock.unlock()
        if args.keep_work:
            args.keep_work.mkdir(parents=True, exist_ok=True)
            for log in work.glob("*.log"):
                shutil.copy(log, args.keep_work / log.name)
        shutil.rmtree(work, ignore_errors=True)

    # Phase 2: join labels to the fixed scores.
    for name, _ in methods:
        if name in collected:
            metrics, diag = score_metrics(proto, collected[name])
            results[name] = metrics
            diagnostics[name] = diag
        else:
            results[name] = dict(WORST)
            failures.setdefault(name, "no scores")

    payload = make_payload(results, diagnostics, failures, proto, contamination, "complete")
    force_write(output, payload_bytes(payload))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
