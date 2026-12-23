"""
Score the CMPB revision runs on the external (JBZ) test set, from Docker pipeline
outputs, in the same way as evaluation/compare_docker_runs.py.

Each subfolder of --runs is one run (full_s3020_a100, no_hips_s3021, ...) holding
the reports_orig_with_phi_predictions.jsonl that process.py writes. Those files
CONTAIN REPORT TEXT and stay outside git. This script writes aggregate numbers only:

  <out>/jbz_runs.csv, <out>/jbz_summary.txt, <out>/jbz_per_tag.txt

Metrics as in the manuscript: entity-level micro precision, recall and F1-score
(exact boundaries and type) and token-coverage detection recall. The run
full_s3020_a100 is byte-identical to the released model, so it must reproduce
Table 2's external column (0.949 / 0.952 / 0.950 / 0.986).

Usage (PowerShell, from the training repo root):
    python evaluation\\score_jbz_runs.py --runs <path\\to\\jbz-run-outputs> --input <path\\to\\docker_input.jsonl>
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "readerstudy"))
from compare_docker_runs import spans  # noqa: E402
from prepare_readerstudy import align_tokens_to_text, char_spans_to_bio  # noqa: E402

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
GROUPS = ("full", "no_hips", "no_synthetic")
NAME = re.compile(r"^(full|no_hips|no_synthetic)_s(\d+)")


def count(gold, pred, toks, acc, per_tag):
    G, P = set(spans(gold)), set(spans(pred))
    acc["tp"] += len(G & P); acc["fp"] += len(P - G); acc["n"] += len(G)
    for s, e, t in G:
        hit = all(x != "O" for x in pred[s:e])
        acc["det"] += hit
        d = per_tag[t]; d["n"] += 1; d["det"] += hit; d["tp"] += (s, e, t) in P
    for s, e, t in P - G:
        per_tag[t]["fp"] += 1


def metrics(a):
    p = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else 0.0
    r = a["tp"] / a["n"] if a["n"] else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "detection_recall": a["det"] / a["n"] if a["n"] else float("nan"), "spans": a["n"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="docker_input.jsonl with the JBZ report texts")
    ap.add_argument("--out", type=Path, default=Path("revision/revision_runs"))
    a = ap.parse_args()

    cases = json.load(open(CASES, encoding="utf-8"))["jbz"]
    txt = {}
    for line in open(a.input, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); txt[r["uid"]] = r["text"]

    results, tags, labels = [], {}, {}
    for d in sorted(p for p in a.runs.iterdir() if p.is_dir()):
        m = NAME.match(d.name)
        f = d / "reports_orig_with_phi_predictions.jsonl"
        if not m or not f.exists():
            continue
        run = {}
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line); run[r["uid"]] = r["label"]
        labels[d.name] = json.dumps(run, sort_keys=True)
        missing = sum(c["uid"] not in run for c in cases)
        if missing:
            print(f"{d.name}: {missing} of {len(cases)} reports missing, skipped")
            continue
        acc = defaultdict(int); per_tag = defaultdict(lambda: defaultdict(int))
        for c in cases:
            toks = c["text_parts"]
            pred = char_spans_to_bio(toks, run[c["uid"]], align_tokens_to_text(toks, txt[c["uid"]]))
            gold = [t.replace("<", "").replace(">", "") for t in c["named_entity_recognition_target"]]
            pred = [t.replace("<", "").replace(">", "") for t in pred]
            count(gold, pred, toks, acc, per_tag)
        res = {"run": d.name, "variant": m.group(1), "seed": m.group(2), **metrics(acc)}
        results.append(res)
        tags[d.name] = {t: {"n": v["n"], "det": v["det"] / v["n"] if v["n"] else float("nan"),
                            "f1": (2 * v["tp"] / (2 * v["tp"] + v["fp"] + (v["n"] - v["tp"]))) if v["n"] + v["fp"] else 0.0}
                        for t, v in per_tag.items()}

    if not results:
        sys.exit(f"No scorable runs under {a.runs}")

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "jbz_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)

    L = ["== External test set (JBZ), Docker pipeline (merging included)",
         f"  {'run':<24}{'P':>8}{'R':>8}{'F1':>8}{'detect':>9}{'spans':>7}"]
    for r in results:
        L.append(f"  {r['run']:<24}{r['precision']:>8.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}"
                 f"{r['detection_recall']:>9.4f}{r['spans']:>7}")
    chk = [r for r in results if r["run"].startswith("full_s3020")]
    if chk:
        c = chk[0]
        ok = (round(c["precision"], 3), round(c["recall"], 3), round(c["f1"], 3), round(c["detection_recall"], 3)) \
            == (0.949, 0.952, 0.950, 0.986)
        L += ["", f"  Check against Table 2 external (0.949 / 0.952 / 0.950 / 0.986): {'OK' if ok else 'MISMATCH'}"]

    same = [n for n in labels if not n.startswith("full_s3020") and chk and labels[n] == labels[chk[0]["run"]]]
    if same:
        L += [f"  WARNING: identical predictions to {chk[0]['run']} (was the mounted model used?): {', '.join(same)}"]

    by = defaultdict(list)
    for r in results:
        by[r["variant"]].append(r)
    full = by.get("full", [])
    L += ["", "== Per setup over seeds (mean, SD, min to max; difference of means to the full setup)"]
    for g in GROUPS:
        rs = by.get(g, [])
        if not rs:
            continue
        for k in ("precision", "recall", "f1", "detection_recall"):
            v = [r[k] for r in rs]
            sd = f"SD {statistics.stdev(v):.4f}" if len(v) > 1 else "SD    -  "
            diff = f"diff {statistics.mean(v) - statistics.mean(r[k] for r in full):+.4f}" if full and g != "full" else ""
            L.append(f"  {g:<14}{k:<18}n={len(v)}  {statistics.mean(v):.4f}  {sd}  {min(v):.4f} to {max(v):.4f}  {diff}")
    rep = "\n".join(L)
    (a.out / "jbz_summary.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep)

    def cell(g, t, k):
        v = [tags[r["run"]][t][k] for r in by.get(g, []) if t in tags[r["run"]]]
        if not v:
            return "-"
        return f"{v[0]:.3f}" if len(v) == 1 else f"{statistics.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}]"

    all_tags = sorted({t for d in tags.values() for t in d},
                      key=lambda t: -max(d[t]["n"] for d in tags.values() if t in d))
    P = ["External test set per category. Each cell = mean over seeds [min to max].", "",
         f"  {'tag':<22}{'n':>6}" + "".join(f"{'F1 ' + g:>24}" for g in GROUPS) + "".join(f"{'det ' + g:>24}" for g in GROUPS)]
    for t in all_tags:
        n = max(d[t]["n"] for d in tags.values() if t in d)
        P.append(f"  {t:<22}{n:>6}" + "".join(f"{cell(g, t, 'f1'):>24}" for g in GROUPS)
                 + "".join(f"{cell(g, t, 'det'):>24}" for g in GROUPS))
    (a.out / "jbz_per_tag.txt").write_text("\n".join(P) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
