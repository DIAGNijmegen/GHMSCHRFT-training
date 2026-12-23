"""
Compare the two ZGT annotation passes, and score GHMSCHRFT on what the first pass missed.

Background (CMPB revision, R1.1, R1.2, R2.1, R3.6, R3.7). At ZGT, annotators
corrected the preliminary model's pre-tags and marked what had to be removed.
dutch-med-hips replaced exactly those spans, and the text came to Radboudumc,
where it was annotated again. So:

  origins/ZGT_batch1.jsonl  first pass (ZGT, starting from the pre-tags)
  final.jsonl               second pass (Radboudumc), the gold standard

A final span that overlaps no first-pass span is PHI that both the preliminary
model and the ZGT annotators missed, and that the second pass found. Its text is
original, not a surrogate. A final span that matches a first-pass span sits on a
surrogate.

The script prints and saves COUNTS ONLY. It never prints or writes report text.

Usage (PowerShell, from the training repo root):
    python evaluation\\annotation_audit\\compare_zgt_passes.py `
        --origins D:\\orig-reports\\annotated\\zgt\\origins\\ZGT_batch1.jsonl `
        --final   D:\\orig-reports\\annotated\\zgt\\final.jsonl `
        --cases   predictions\\cases_GHMSCHRFT-v1.json `
        --out     revision\\zgt_passes

--cases is the file postprocess_predictions.py --save-cases wrote. It holds the
ZGT test reports with gold and predicted BIO tags, and is used to score
GHMSCHRFT's token-coverage detection on each group of spans.
"""
import argparse
import difflib
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DROP = {"<OVERIG>"}


def norm_tag(t: str) -> str:
    return t.replace("<STUDIE-NAAM>", "<STUDIE_NAAM>").replace("<RAPPORT_ID.T_NUMMER>", "<RAPPORT_ID>")


def load_jsonl(path: Path):
    recs = {}
    dup = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r["uid"])
            if uid in recs:
                dup += 1
                continue
            labels = [(int(s), int(e), norm_tag(t)) for s, e, t in r.get("label", [])]
            recs[uid] = {"text": r["text"], "labels": labels}
    return recs, dup


def offset_mapper(a: str, b: str):
    """Map character offsets in a onto b. Returns (map_fn, texts_equal)."""
    if a == b:
        return (lambda i: i), True
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()

    def m(i):
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i < i2 or (i == i2 and tag == "equal" and i2 == len(a)):
                return j1 + (i - i1) if tag == "equal" else j1
        return len(b)
    return m, False


def overlaps(s1, e1, s2, e2):
    return s1 < e2 and s2 < e1


def classify(final_labels, first_labels):
    """Return per-final-span class, and the first-pass spans with no final overlap."""
    out = []
    for s, e, t in final_labels:
        ov = [(s2, e2, t2) for s2, e2, t2 in first_labels if overlaps(s, e, s2, e2)]
        if not ov:
            out.append("added")
        elif any(s2 == s and e2 == e and t2 == t for s2, e2, t2 in ov):
            out.append("kept_exact")
        elif any(s2 == s and e2 == e for s2, e2, _ in ov):
            out.append("kept_retagged")
        else:
            out.append("kept_rebounded")
    removed = [(s2, e2, t2) for s2, e2, t2 in first_labels
               if not any(overlaps(s, e, s2, e2) for s, e, _ in final_labels)]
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


def detected(s, e, tok_spans, pred):
    idx = [k for k, sp in enumerate(tok_spans) if sp and overlaps(s, e, sp[0], sp[1])]
    if not idx:
        return None
    return all(pred[k] != "O" for k in idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origins", type=Path, required=True)
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("revision/zgt_passes"))
    args = ap.parse_args()

    first, dup1 = load_jsonl(args.origins)
    final, dup2 = load_jsonl(args.final)
    common = sorted(set(first) & set(final), key=lambda x: int(x) if x.isdigit() else x)
    info = {
        "first_pass_reports": len(first), "final_reports": len(final),
        "matched_by_uid": len(common), "only_first_pass": len(set(first) - set(final)),
        "only_final": len(set(final) - set(first)),
        "duplicate_uids_skipped": {"first": dup1, "final": dup2},
    }

    test_cases = {}
    if args.cases:
        cases = json.load(open(args.cases, encoding="utf-8"))
        for c in cases.get("zgt", []):
            test_cases[str(c["uid"]).removeprefix("orig-")] = c
    info["zgt_test_cases_in_cases_file"] = len(test_cases)

    per_tag = defaultdict(Counter)
    removed_tag = Counter()
    det = defaultdict(lambda: defaultdict(Counter))
    gold_sanity = Counter()
    texts_equal = 0
    spans_in_changed_text = 0
    docs_with_added = Counter()
    tok_missing = 0
    test_docs_scored = 0

    for uid in common:
        a, b = first[uid], final[uid]
        m, same = offset_mapper(a["text"], b["text"])
        texts_equal += same
        first_mapped = []
        for s, e, t in a["labels"]:
            if t in DROP:
                continue
            ms, me = m(s), m(e)
            if not same and a["text"][s:e] != b["text"][ms:me]:
                spans_in_changed_text += 1
            first_mapped.append((ms, me, t))
        final_labels = [(s, e, t) for s, e, t in b["labels"] if t not in DROP]
        cls, removed = classify(final_labels, first_mapped)
        split = "test" if uid in test_cases else "train_val"
        for (s, e, t), c in zip(final_labels, cls):
            per_tag[t][c] += 1
            per_tag["ALL"][c] += 1
        for _, _, t in removed:
            removed_tag[t] += 1
            removed_tag["ALL"] += 1
        docs_with_added[split] += any(c == "added" for c in cls)
        docs_with_added[split + "_docs"] += 1

        if split == "test":
            c = test_cases[uid]
            toks, pred, gold = c["text_parts"], c["named_entity_recognition"], c["named_entity_recognition_target"]
            tsp, miss = token_spans(b["text"], toks)
            tok_missing += miss
            test_docs_scored += 1
            for (s, e, t), cl in zip(final_labels, cls):
                group = "added" if cl == "added" else "first_pass"
                d = detected(s, e, tsp, pred)
                key = "unaligned" if d is None else ("detected" if d else "missed")
                det[group][t][key] += 1
                det[group]["ALL"][key] += 1
                g = detected(s, e, tsp, gold)
                gold_sanity["gold_tokens_tagged" if g else ("unaligned" if g is None else "gold_tokens_O")] += 1

    info.update({
        "reports_with_identical_text": texts_equal,
        "first_pass_spans_whose_text_differs_in_final": spans_in_changed_text,
        "test_reports_scored": test_docs_scored,
        "test_tokens_not_found_in_final_text": tok_missing,
        "sanity_final_spans_vs_case_gold_tags": dict(gold_sanity),
        "reports_with_at_least_one_added_span": dict(docs_with_added),
    })

    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "info": info,
        "final_spans_by_class": {t: dict(c) for t, c in sorted(per_tag.items())},
        "first_pass_spans_removed_in_second_pass": dict(removed_tag),
        "ghmschrft_detection_test": {g: {t: dict(c) for t, c in sorted(v.items())} for g, v in det.items()},
    }
    (args.out / "zgt_passes.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["== Matching and checks"]
    lines += [f"  {k}: {v}" for k, v in info.items()]
    lines += ["", "== Final (gold) spans by what the first pass had, all ZGT reports",
              f"  {'tag':<24}{'total':>7}{'exact':>7}{'retag':>7}{'rebound':>8}{'added':>7}{'added%':>8}{'removed':>9}"]
    for t, c in sorted(per_tag.items(), key=lambda x: (x[0] != "ALL", -sum(x[1].values()))):
        n = sum(c.values())
        lines.append(f"  {t:<24}{n:>7}{c['kept_exact']:>7}{c['kept_retagged']:>7}{c['kept_rebounded']:>8}"
                     f"{c['added']:>7}{100 * c['added'] / n:>7.1f}%{removed_tag[t]:>9}")
    if det:
        lines += ["", "== GHMSCHRFT token-coverage detection, ZGT test set",
                  f"  {'group':<12}{'tag':<24}{'spans':>7}{'detected':>10}{'recall':>8}{'unaligned':>10}"]
        for g in ("first_pass", "added"):
            for t, c in sorted(det[g].items(), key=lambda x: (x[0] != "ALL", -sum(x[1].values()))):
                n = c["detected"] + c["missed"]
                r = f"{c['detected'] / n:.3f}" if n else "-"
                lines.append(f"  {g:<12}{t:<24}{n:>7}{c['detected']:>10}{r:>8}{c['unaligned']:>10}")
    report = "\n".join(lines)
    (args.out / "zgt_passes.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nSaved {args.out / 'zgt_passes.json'} and zgt_passes.txt (counts only).")


if __name__ == "__main__":
    main()
