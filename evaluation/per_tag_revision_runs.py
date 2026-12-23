"""
Per-category results of the CMPB revision runs, with the share of training
examples that the 50 synthetic reports contribute per category (R3.10, R3.11).

Reads <run>/results/cases_merged.json (written by score_revision_runs.py) for every
run under --root, and the training file of one full run to count training
entities per category, split into synthetic and other rows.

Prints and saves COUNTS AND RATES ONLY.

Usage (PowerShell, from the training repo root):
    python evaluation\\per_tag_revision_runs.py --root <experiment-root>\\revision
"""
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TASK = "Task302_anonymisation_ner_aug"


def entities(tags):
    out, cur = [], None
    for i, t in enumerate(tags):
        if t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[2] != t[2:])):
            if cur:
                out.append(tuple(cur))
            cur = [i, i + 1, t[2:]]
        elif t.startswith("I-") and cur:
            cur[1] = i + 1
        else:
            if cur:
                out.append(tuple(cur))
            cur = None
    if cur:
        out.append(tuple(cur))
    return out


def per_tag(cases):
    c = defaultdict(Counter)
    for x in cases:
        g, p = set(entities(x["named_entity_recognition_target"])), set(entities(x["named_entity_recognition"]))
        pred = x["named_entity_recognition"]
        for e in g:
            c[e[2]]["gold"] += 1
            c[e[2]]["tp"] += e in p
            c[e[2]]["det"] += all(t != "O" for t in pred[e[0]:e[1]])
        for e in p - g:
            c[e[2]]["fp"] += 1
    out = {}
    for tag, k in c.items():
        P = k["tp"] / (k["tp"] + k["fp"]) if k["tp"] + k["fp"] else 0.0
        R = k["tp"] / k["gold"] if k["gold"] else 0.0
        out[tag] = {"n": k["gold"], "f1": 2 * P * R / (P + R) if P + R else 0.0,
                    "det": k["det"] / k["gold"] if k["gold"] else float("nan")}
    return out


def is_synthetic(r):
    return r.get("source") == "synthetic" or str(r.get("uid", "")).startswith("synthetic-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--train-run", default=None, help="Run whose training file is counted (default: first full_* run)")
    ap.add_argument("--out", type=Path, default=Path("revision/revision_runs"))
    args = ap.parse_args()

    runs = sorted(p.parent.parent.name for p in args.root.glob("*/results/cases_merged.json"))
    groups = defaultdict(list)
    for run in runs:
        m = re.match(r"(full|no_hips|no_synthetic|no_aug)_s\d+", run)
        if m:
            groups[m.group(1)].append(run)
    scores = {run: per_tag(json.load(open(args.root / run / "results" / "cases_merged.json", encoding="utf-8"))["main"])
              for run in runs}

    train_run = args.train_run or (groups["full"][0] if groups["full"] else None)
    syn, other = Counter(), Counter()
    if train_run:
        tf = args.root / train_run / "algorithm-input" / f"{TASK}-fold0" / "nlp-training-dataset.json"
        for r in json.load(open(tf, encoding="utf-8")):
            tgt = r.get("named_entity_recognition_target") or []
            for e in entities(tgt):
                (syn if is_synthetic(r) else other)[e[2]] += 1

    tags = sorted({t for s in scores.values() for t in s} | set(syn),
                  key=lambda t: -(syn[t] / max(1, syn[t] + other[t])))
    L = [f"Training entities from {train_run} (synthetic rows / all rows); test results on the internal test set.",
         "Each cell = mean over seeds [min to max]. Detection recall = token coverage.", "",
         f"  {'tag':<22}{'train syn/all':>15}{'syn%':>6}{'test n':>8}"
         f"{'F1 full':>22}{'F1 no_syn':>22}{'F1 no_hips':>22}{'det full':>22}{'det no_syn':>22}{'det no_hips':>22}"]

    def cell(group, tag, key):
        v = [scores[r][tag][key] for r in groups.get(group, []) if tag in scores[r]]
        if not v:
            return "-"
        if len(v) == 1:
            return f"{v[0]:.3f}"
        return f"{statistics.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}]"

    rows = []
    for t in tags:
        n = next((scores[r][t]["n"] for r in runs if t in scores[r]), 0)
        share = syn[t] / max(1, syn[t] + other[t])
        flag = " <" if share >= 0.2 else ""
        L.append(f"  {t:<22}{f'{syn[t]}/{syn[t] + other[t]}':>15}{100 * share:>5.0f}%{n:>8}"
                 f"{cell('full', t, 'f1'):>22}{cell('no_synthetic', t, 'f1'):>22}{cell('no_hips', t, 'f1'):>22}"
                 f"{cell('full', t, 'det'):>22}{cell('no_synthetic', t, 'det'):>22}{cell('no_hips', t, 'det'):>22}{flag}")
        rows.append({"tag": t, "train_synthetic": syn[t], "train_all": syn[t] + other[t], "test_n": n,
                     **{f"{g}|{k}": [scores[r][t][k] for r in groups.get(g, []) if t in scores[r]]
                        for g in ("full", "no_synthetic", "no_hips") for k in ("f1", "det")}})
    L += ["", "  < = the synthetic reports supply at least 20% of the training examples of this category.",
          "  Differences inside the seed ranges are not meaningful."]
    rep = "\n".join(L)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "per_tag.txt").write_text(rep + "\n", encoding="utf-8")
    (args.out / "per_tag.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
