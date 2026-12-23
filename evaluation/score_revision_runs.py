"""
Score all CMPB revision training runs on the internal test set, in one table.

For every run folder under --root that has model/<fold>/nlp-predictions-dataset.json,
this loads the predictions with DragonEval exactly as postprocess_predictions.py
does, scores them before and after the entity merging step, and writes:

  <run>/results/cases_merged.json   per-report gold and predictions (CONTAINS TOKENS,
                                     stays on the experiment drive, not in git)
  <out>/runs.csv, <out>/summary.txt aggregate numbers only (safe for the repo)

Metrics, as in the manuscript: entity-level micro precision, recall and F1-score
(exact boundaries and type), and token-coverage detection recall (a gold span
counts as detected when all its tokens get a non-O label). The scorer was checked
against predictions/cases_GHMSCHRFT-v1.json, where it reproduces the published
internal results (F1-score 0.943, detection recall 0.983).

"Raw" is before merging of adjacent fragments, "merged" after it. The difference
between the two is the post-processing ablation (R3.10).

Usage (PowerShell, from the training repo root):
    python evaluation\\score_revision_runs.py --root <experiment-root>\\revision
"""
import argparse
import contextlib
import csv
import io
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import postprocess_predictions as pp  # noqa: E402
from dragon_eval.evaluation import TASK_TYPE, DragonEval, EvalType  # noqa: E402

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


def score(rows):
    tp = fp = fn = det = tot = 0
    for gold_tags, pred_tags in rows:
        g, p = set(entities(gold_tags)), set(entities(pred_tags))
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
        for s, e, _ in g:
            tot += 1
            det += all(x != "O" for x in pred_tags[s:e])
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"precision": P, "recall": R, "f1": F, "detection_recall": det / tot if tot else 0.0, "entities": tot}


def rows_of(df, source=None):
    sel = df if source is None else df[df["source"] == source]
    return [(list(r["named_entity_recognition_target"]), list(r["named_entity_recognition"])) for _, r in sel.iterrows()]


def describe(run):
    m = re.match(r"(full|no_hips|no_synthetic|no_aug)_s(\d+)(?:_(\w+))?$", run)
    if not m:
        return run, "", ""
    variant, seed, tag = m.groups()
    return variant + (f"_{tag}" if tag and tag != "a100" else ""), seed, tag or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--published", type=Path, default=Path("predictions/cases_GHMSCHRFT-v1.json"))
    ap.add_argument("--out", type=Path, default=Path("revision/revision_runs"))
    args = ap.parse_args()

    runs = args.runs or sorted(p.parent.parent.parent.name for p in
                               args.root.glob(f"*/model/{TASK}-fold0/nlp-predictions-dataset.json"))
    TASK_TYPE[TASK] = EvalType.SINGLE_LABEL_NER
    results = []
    sources = set()

    if args.published.exists():
        pub = json.load(open(args.published, encoding="utf-8"))["main"]
        r = {"run": "published model", "variant": "published", "seed": "", "tag": ""}
        r.update({f"merged_{k}": v for k, v in score([(c["named_entity_recognition_target"], c["named_entity_recognition"]) for c in pub]).items()})
        for src in sorted({c["source"] for c in pub}):
            sources.add(src)
            s = score([(c["named_entity_recognition_target"], c["named_entity_recognition"]) for c in pub if c["source"] == src])
            r[f"{src}|f1"], r[f"{src}|detection_recall"] = s["f1"], s["detection_recall"]
        results.append(r)

    for run in runs:
        d = args.root / run
        variant, seed, tag = describe(run)
        print(f"scoring {run} ...", flush=True)
        (d / "results").mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev = DragonEval(folds=[0], tasks=[TASK], ground_truth_path=d / "test-set",
                            predictions_path=d / "model", output_file=d / "results" / "dragon_eval.json")
            ev.evaluate()
            raw = ev._cases.copy()
            pp.apply_merging_and_evaluate(ev, detection=False)
            merged = ev._cases
        r = {"run": run, "variant": variant, "seed": seed, "tag": tag}
        r.update({f"raw_{k}": v for k, v in score(rows_of(raw)).items()})
        r.update({f"merged_{k}": v for k, v in score(rows_of(merged)).items()})
        if "source" in merged.columns:
            for src in sorted(merged["source"].dropna().unique()):
                sources.add(src)
                s = score(rows_of(merged, src))
                r[f"{src}|f1"], r[f"{src}|detection_recall"] = s["f1"], s["detection_recall"]
        results.append(r)
        cases = [{"uid": row["uid"], "source": row.get("source", ""), "text_parts": list(row["text_parts"]),
                  "named_entity_recognition_target": list(row["named_entity_recognition_target"]),
                  "named_entity_recognition": list(row["named_entity_recognition"])} for _, row in merged.iterrows()]
        (d / "results").mkdir(parents=True, exist_ok=True)
        with open(d / "results" / "cases_merged.json", "w", encoding="utf-8") as f:
            json.dump({"main": cases}, f)

    args.out.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in results for k in r}, key=lambda k: (k not in ("run", "variant", "seed", "tag"), k))
    with open(args.out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)

    L = ["== Internal test set, after merging (as in the manuscript)",
         f"  {'run':<22}{'P':>8}{'R':>8}{'F1':>8}{'detect':>9}{'F1 raw':>9}{'det raw':>9}"]
    for r in results:
        raw_f = f"{r['raw_f1']:.4f}" if "raw_f1" in r else "-"
        raw_d = f"{r['raw_detection_recall']:.4f}" if "raw_detection_recall" in r else "-"
        L.append(f"  {r['run']:<22}{r['merged_precision']:>8.4f}{r['merged_recall']:>8.4f}{r['merged_f1']:>8.4f}"
                 f"{r['merged_detection_recall']:>9.4f}{raw_f:>9}{raw_d:>9}")

    seeds = [r for r in results if r["variant"] == "full"]
    if len(seeds) >= 2:
        L += ["", f"== Seed spread, full model, {len(seeds)} seeds (mean, SD, min to max)"]
        for k in ("merged_f1", "merged_detection_recall", "merged_precision", "merged_recall", "raw_f1"):
            v = [r[k] for r in seeds if k in r]
            L.append(f"  {k:<26}{statistics.mean(v):.4f}  SD {statistics.stdev(v):.4f}  {min(v):.4f} to {max(v):.4f}")
        lo_f, hi_f = min(r["merged_f1"] for r in seeds), max(r["merged_f1"] for r in seeds)
        lo_d, hi_d = min(r["merged_detection_recall"] for r in seeds), max(r["merged_detection_recall"] for r in seeds)
        mf = statistics.mean(r["merged_f1"] for r in seeds)
        md = statistics.mean(r["merged_detection_recall"] for r in seeds)
        L += ["", "== Ablations and other runs against the seed mean (difference; * = outside the seed range)"]
        for r in results:
            if r["variant"] in ("full", "published"):
                continue
            f, d = r["merged_f1"], r["merged_detection_recall"]
            L.append(f"  {r['run']:<22} F1 {f - mf:+.4f}{'*' if not lo_f <= f <= hi_f else ' '}   "
                     f"detection recall {d - md:+.4f}{'*' if not lo_d <= d <= hi_d else ' '}")
        groups = {}
        for r in results:
            if r["variant"] not in ("full", "published"):
                groups.setdefault(r["variant"], []).append(r)
        L += ["", "== Ablations over their seeds (mean, SD, min to max; difference of means to the full model)"]
        for g, rs in sorted(groups.items()):
            for k, ref in (("merged_f1", mf), ("merged_detection_recall", md)):
                v = [r[k] for r in rs if k in r]
                sd = f"SD {statistics.stdev(v):.4f}" if len(v) > 1 else "SD    -  "
                L.append(f"  {g:<14}{k:<26}n={len(v)}  {statistics.mean(v):.4f}  {sd}  {min(v):.4f} to {max(v):.4f}  "
                         f"diff {statistics.mean(v) - ref:+.4f}")
        L += ["", "== Post-processing (merging) effect, full-model seeds (merged minus raw)"]
        for k in ("f1", "detection_recall"):
            diffs = [r[f"merged_{k}"] - r[f"raw_{k}"] for r in seeds if f"raw_{k}" in r]
            if diffs:
                L.append(f"  {k:<20} mean {statistics.mean(diffs):+.4f}  min {min(diffs):+.4f}  max {max(diffs):+.4f}")

    if sources:
        L += ["", "== Per dataset, after merging: F1 / detection recall"]
        srcs = sorted(sources)
        L.append(f"  {'run':<22}" + "".join(f"{s[:22]:>26}" for s in srcs))
        for r in results:
            L.append(f"  {r['run']:<22}" + "".join(
                f"{(format(r[s + '|f1'], '.3f') + ' / ' + format(r[s + '|detection_recall'], '.3f')) if s + '|f1' in r else '-':>26}" for s in srcs))
    rep = "\n".join(L)
    (args.out / "summary.txt").write_text(rep + "\n", encoding="utf-8")
    print("\n" + rep)
    print(f"\nSaved {args.out / 'runs.csv'} and summary.txt (aggregates only). Per-run cases stay in <run>/results/.")


if __name__ == "__main__":
    main()
