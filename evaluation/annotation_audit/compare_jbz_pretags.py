"""
Compare the preliminary model's pre-tags at JBZ with the final JBZ annotations,
and score GHMSCHRFT on the spans the annotators added.

Background (CMPB revision, R1.1, R2.1, R3.6, R3.7: anchoring on pre-tagging).
At JBZ the preliminary model tagged the reports first
(output/<type>/reports_orig_with_phi_predictions.jsonl), and annotators corrected
those tags in Doccano (annotated/<type>.jsonl). A span in the annotations that
overlaps no pre-tag is one the preliminary model missed and an annotator added.
GHMSCHRFT's recall on those spans is the "recall on spans the preliminary model
missed" that Reviewer 1 asks for.

COUNTS ONLY. The script never prints or writes report text.

Usage:
    python evaluation/annotation_audit/compare_jbz_pretags.py \
        --jbz-dir <home>/Documents/report_anonymizer/JBZ_orig \
        --cases predictions/cases_GHMSCHRFT-v1.json \
        --out revision/jbz_pretags
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ANNOTATED = {"radiology": "radiology.jsonl", "pathology": "pathology.jsonl", "SEH": "SEH.jsonl"}
PRETAGS = {"radiology": ["radiology", "radiologyv2"], "pathology": ["pathology"], "SEH": ["SEH"]}
DROP = {"<OVERIG>"}


def h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def labels_of(r):
    return [(int(s), int(e), t) for s, e, t in r.get("label", []) if t not in DROP]


def overlaps(s1, e1, s2, e2):
    return s1 < e2 and s2 < e1


def classify(gold, pre):
    out = []
    for s, e, t in gold:
        ov = [(s2, e2, t2) for s2, e2, t2 in pre if overlaps(s, e, s2, e2)]
        if not ov:
            out.append("added")
        elif any(s2 == s and e2 == e and t2 == t for s2, e2, t2 in ov):
            out.append("kept_exact")
        elif any(s2 == s and e2 == e for s2, e2, _ in ov):
            out.append("kept_retagged")
        else:
            out.append("kept_rebounded")
    removed = [p for p in pre if not any(overlaps(s, e, p[0], p[1]) for s, e, _ in gold)]
    return out, removed


def token_spans(text, tokens):
    pos, spans, missing = 0, [], 0
    for tok in tokens:
        i = text.find(tok, pos)
        if i < 0:
            spans.append(None)
            missing += 1
            continue
        spans.append((i, i + len(tok)))
        pos = i + len(tok)
    return spans, missing


def covered(s, e, tsp, tags):
    idx = [k for k, sp in enumerate(tsp) if sp and overlaps(s, e, sp[0], sp[1])]
    if not idx:
        return None
    return all(tags[k] != "O" for k in idx)


def bio_entities(tags):
    ents, cur = [], None
    for i, t in enumerate(tags):
        if t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[2] != t[2:])):
            if cur:
                ents.append(cur)
            cur = [i, i + 1, t[2:]]
        elif t.startswith("I-") and cur:
            cur[1] = i + 1
        else:
            if cur:
                ents.append(cur)
            cur = None
    if cur:
        ents.append(cur)
    return ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jbz-dir", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("revision/jbz_pretags"))
    args = ap.parse_args()

    info = Counter()
    per_tag = defaultdict(Counter)
    per_type = defaultdict(Counter)
    removed_tag = Counter()
    annotated = []  # (type, text, gold labels, classes)

    for rtype, fname in ANNOTATED.items():
        pre = {}
        for sub in PRETAGS[rtype]:
            p = args.jbz_dir / "output" / sub / "reports_orig_with_phi_predictions.jsonl"
            for r in read_jsonl(p):
                pre[h(r["text"])] = labels_of(r)
        for r in read_jsonl(args.jbz_dir / "annotated" / fname):
            info["annotated_reports"] += 1
            key = h(r["text"])
            if key not in pre:
                info["annotated_reports_without_identical_pretag_text"] += 1
                continue
            gold = labels_of(r)
            cls, removed = classify(gold, pre[key])
            info["reports_compared"] += 1
            for (s, e, t), c in zip(gold, cls):
                per_tag[t][c] += 1
                per_tag["ALL"][c] += 1
                per_type[rtype][c] += 1
            for _, _, t in removed:
                removed_tag[t] += 1
                removed_tag["ALL"] += 1
                per_type[rtype]["removed"] += 1
            info["reports_with_an_added_span"] += any(c == "added" for c in cls)
            annotated.append((rtype, r["text"], gold, cls))

    det = defaultdict(lambda: defaultdict(Counter))
    overall = Counter()
    if args.cases:
        cases = json.load(open(args.cases, encoding="utf-8")).get("jbz", [])
        info["jbz_cases_in_cases_file"] = len(cases)
        for c in cases:
            toks, pred, gold_bio = c["text_parts"], c["named_entity_recognition"], c["named_entity_recognition_target"]
            # GHMSCHRFT token-coverage detection recall over the case gold, as in the paper
            for s, e, _ in bio_entities(gold_bio):
                overall["detected" if all(p != "O" for p in pred[s:e]) else "missed"] += 1
            match = None
            for a in annotated:
                tsp, miss = token_spans(a[1], toks)
                if miss == 0:
                    match = (a, tsp)
                    break
            if match is None:
                info["jbz_cases_not_matched_to_annotations"] += 1
                continue
            info["jbz_cases_matched"] += 1
            (rtype, _, gold, cls), tsp = match
            for (s, e, t), cl in zip(gold, cls):
                g = covered(s, e, tsp, gold_bio)
                info["sanity_annotated_span_tagged_in_case_gold" if g else "sanity_annotated_span_NOT_in_case_gold"] += 1
                if not g:
                    continue
                d = covered(s, e, tsp, pred)
                group = "added" if cl == "added" else "pretagged"
                key = "detected" if d else "missed"
                det[group][t][key] += 1
                det[group]["ALL"][key] += 1
                det[group + "_by_type"][rtype][key] += 1

    args.out.mkdir(parents=True, exist_ok=True)
    result = {"info": dict(info), "by_tag": {t: dict(c) for t, c in per_tag.items()},
              "by_type": {t: dict(c) for t, c in per_type.items()},
              "pretags_removed_by_annotators": dict(removed_tag),
              "ghmschrft_overall_jbz_detection_from_cases": dict(overall),
              "ghmschrft_detection": {g: {t: dict(c) for t, c in v.items()} for g, v in det.items()}}
    (args.out / "jbz_pretags.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    L = ["== Matching and checks"] + [f"  {k}: {v}" for k, v in sorted(info.items())]
    n = sum(overall.values())
    if n:
        L.append(f"  GHMSCHRFT JBZ detection recall in cases file: {overall['detected']}/{n} = {overall['detected'] / n:.4f}")
    L += ["", "== Final JBZ annotations against the preliminary model's pre-tags",
          f"  {'tag':<24}{'total':>7}{'exact':>7}{'retag':>7}{'rebound':>8}{'added':>7}{'added%':>8}{'pretag removed':>16}"]
    for t, c in sorted(per_tag.items(), key=lambda x: (x[0] != "ALL", -sum(x[1].values()))):
        tot = sum(c.values())
        L.append(f"  {t:<24}{tot:>7}{c['kept_exact']:>7}{c['kept_retagged']:>7}{c['kept_rebounded']:>8}"
                 f"{c['added']:>7}{100 * c['added'] / tot:>7.1f}%{removed_tag[t]:>16}")
    L += ["", "  by report type"]
    for t, c in per_type.items():
        tot = sum(v for k, v in c.items() if k != "removed")
        L.append(f"  {t:<24}{tot:>7}{c['kept_exact']:>7}{c['kept_retagged']:>7}{c['kept_rebounded']:>8}"
                 f"{c['added']:>7}{100 * c['added'] / max(tot, 1):>7.1f}%{c['removed']:>16}")
    if det:
        L += ["", "== GHMSCHRFT token-coverage detection on JBZ, by whether the pre-tagging had the span",
              f"  {'group':<20}{'tag':<24}{'spans':>7}{'detected':>10}{'recall':>8}"]
        for g in ("pretagged", "added", "pretagged_by_type", "added_by_type"):
            for t, c in sorted(det[g].items(), key=lambda x: (x[0] != "ALL", -sum(x[1].values()))):
                m = c["detected"] + c["missed"]
                L.append(f"  {g:<20}{t:<24}{m:>7}{c['detected']:>10}{c['detected'] / m:>8.3f}")
    rep = "\n".join(L)
    (args.out / "jbz_pretags.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
