"""
Category counts per data split (reviewer 3.5) and train-test overlap checks
(reviewer 3.8). Prints and saves counts only, never report text.

Part 1  PHI spans per category in training (original, HIPS copy, synthetic),
        validation, internal test and external test.
Part 2  Similarity of every test report to its closest training report
        (Jaccard similarity of 5-word sequences, estimated with MinHash), and
        detection recall / entity F1 for test reports with and without a
        similar training report.
Part 3  For every test PHI span, whether the same string was labeled as PHI
        anywhere in training, and detection recall for seen versus unseen
        strings.

Usage (PowerShell, from the training repo root):
    python evaluation\\split_checks.py `
        --algorithm-input <experiment-root>\\revision\\full_s3020_a100\\algorithm-input\\Task302_anonymisation_ner_aug-fold0
Output: revision\\split_checks\\split_checks.txt and .json (counts only).
"""
import argparse, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
K = 5          # words per shingle
PERMS = 128    # MinHash permutations
P = np.uint64(4294967311)  # prime > 2^32
BINS = [(0.9, 1.01, ">= 0.9"), (0.7, 0.9, "0.7-0.9"), (0.5, 0.7, "0.5-0.7"),
        (0.3, 0.5, "0.3-0.5"), (0.0, 0.3, "< 0.3")]


def spans(tags):
    out, cur = [], None
    for i, t in enumerate(tags):
        t = t.replace("<", "").replace(">", "")
        if t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[2] != t[2:])):
            if cur: out.append(tuple(cur))
            cur = [i, i + 1, t[2:]]
        elif t.startswith("I-") and cur:
            cur[1] = i + 1
        else:
            if cur: out.append(tuple(cur))
            cur = None
    if cur: out.append(tuple(cur))
    return out


def norm_tag(t):
    t = t.replace("<", "").replace(">", "")
    return "RAPPORT_ID" if t.startswith("RAPPORT_ID") else t


def kind(r):
    uid = str(r.get("uid", ""))
    if r.get("source") == "synthetic" or uid.startswith("synthetic-"): return "synthetic"
    if uid.startswith("hips-"): return "hips"
    return "orig"


def words(toks):
    return [t.lower() for t in toks if not re.fullmatch(r"\W+", t)]


def h32(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


rng = np.random.default_rng(2026)
A = rng.integers(1, 2**32 - 1, PERMS, dtype=np.uint64)
B = rng.integers(0, 2**32 - 1, PERMS, dtype=np.uint64)


def signature(toks):
    w = words(toks)
    sh = {h32(" ".join(w[i:i + K])) for i in range(max(1, len(w) - K + 1))}
    x = np.fromiter(sh, dtype=np.uint64)
    return ((A[:, None] * x[None, :] + B[:, None]) % P).min(axis=1)


def phi_string(toks, s, e):
    return " ".join(words(toks[s:e]))


def scores(cases):
    tp = fp = gold = det = 0
    for c in cases:
        g = set(spans(c["named_entity_recognition_target"])); p = set(spans(c["named_entity_recognition"]))
        pred = c["named_entity_recognition"]
        tp += len(g & p); fp += len(p - g); gold += len(g)
        det += sum(all(x != "O" for x in pred[s:e]) for s, e, _ in g)
    P_ = tp / (tp + fp) if tp + fp else 0; R = tp / gold if gold else 0
    return {"reports": len(cases), "spans": gold, "f1": round(2 * P_ * R / (P_ + R), 4) if P_ + R else 0,
            "det_recall": round(det / gold, 4) if gold else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm-input", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("revision/split_checks"))
    a = ap.parse_args()
    load = lambda n: json.load(open(a.algorithm_input / n, encoding="utf-8"))
    train, val = load("nlp-training-dataset.json"), load("nlp-validation-dataset.json")
    cs = json.load(open(CASES, encoding="utf-8"))
    test = {"internal test": cs["main"], "external test": cs["jbz"]}
    L, J = [], {}

    # ---------------- Part 1
    cols = {"train orig": [r for r in train if kind(r) == "orig"],
            "train HIPS": [r for r in train if kind(r) == "hips"],
            "train synth": [r for r in train if kind(r) == "synthetic"],
            "val orig": [r for r in val if kind(r) == "orig"],
            "val HIPS": [r for r in val if kind(r) == "hips"],
            **test}
    counts = {k: Counter(norm_tag(t) for r in rows for _, _, t in spans(r["named_entity_recognition_target"]))
              for k, rows in cols.items()}
    tags = sorted(set().union(*counts.values()), key=lambda t: -counts["train orig"][t])
    L.append("PART 1  PHI spans per category and split")
    L.append("  reports: " + ", ".join(f"{k} {len(v)}" for k, v in cols.items()))
    L.append("  " + f"{'tag':<20}" + "".join(f"{k:>14}" for k in cols))
    for t in tags:
        L.append("  " + f"{t:<20}" + "".join(f"{counts[k][t]:>14}" for k in cols))
    L.append("  " + f"{'total':<20}" + "".join(f"{sum(counts[k].values()):>14}" for k in cols))
    srcs = Counter(r.get("source", "?") for r in cols["train orig"])
    L.append("  train orig reports by source: " + dict(srcs).__repr__())
    J["part1"] = {"reports": {k: len(v) for k, v in cols.items()}, "counts": {k: dict(v) for k, v in counts.items()}}

    # ---------------- Part 2
    ref = cols["train orig"] + cols["train synth"]
    S = np.stack([signature(r["text_parts"]) for r in ref])
    exact_train = {h32(" ".join(words(r["text_parts"]))) for r in ref}
    L.append("")
    L.append(f"PART 2  closest training report (Jaccard of {K}-word sequences, MinHash {PERMS}); "
             f"compared against {len(ref)} original and synthetic training reports")
    J["part2"] = {}
    for name, cases in test.items():
        sims = np.array([(S == signature(c["text_parts"])).mean(axis=1).max() for c in cases])
        exact = sum(h32(" ".join(words(c["text_parts"]))) in exact_train for c in cases)
        L.append(f"  {name}: {len(cases)} reports, identical word sequence in training: {exact}, "
                 f"median max-similarity {np.median(sims):.2f}")
        row = {}
        for lo, hi, lab in BINS:
            sel = [c for c, s in zip(cases, sims) if lo <= s < hi]
            sc = scores(sel) if sel else {"reports": 0}
            row[lab] = sc
            L.append(f"    similarity {lab:<8} {sc}")
        hi_ = [c for c, s in zip(cases, sims) if s >= 0.5]; lo_ = [c for c, s in zip(cases, sims) if s < 0.5]
        L.append(f"    >= 0.5 together: {scores(hi_) if hi_ else '-'}")
        L.append(f"    <  0.5 together: {scores(lo_) if lo_ else '-'}")
        J["part2"][name] = {"exact": exact, "median": float(np.median(sims)), "bins": row}

    # ---------------- Part 3
    seen = set()
    for r in train:
        for s, e, t in spans(r["named_entity_recognition_target"]):
            seen.add(phi_string(r["text_parts"], s, e))
    L.append("")
    L.append("PART 3  test PHI strings already labeled in training (any category, case-insensitive)")
    J["part3"] = {}
    for name, cases in test.items():
        tab = defaultdict(Counter)
        for c in cases:
            pred = c["named_entity_recognition"]
            for s, e, t in spans(c["named_entity_recognition_target"]):
                k = "seen" if phi_string(c["text_parts"], s, e) in seen else "unseen"
                d = all(x != "O" for x in pred[s:e])
                for g in ("all", norm_tag(t)):
                    tab[(g, k)]["n"] += 1; tab[(g, k)]["det"] += d
        L.append(f"  {name}")
        out = {}
        for g in ["all"] + tags:
            parts = []
            for k in ("seen", "unseen"):
                n, d = tab[(g, k)]["n"], tab[(g, k)]["det"]
                parts.append(f"{k} {n:>5} det {d / n:.3f}" if n else f"{k} {n:>5} det   -  ")
                out.setdefault(g, {})[k] = {"n": n, "det": d}
            if tab[(g, "seen")]["n"] + tab[(g, "unseen")]["n"]:
                L.append(f"    {g:<20} " + "   ".join(parts))
        J["part3"][name] = out

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "split_checks.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "split_checks.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
