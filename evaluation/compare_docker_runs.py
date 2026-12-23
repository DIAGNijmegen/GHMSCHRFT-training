"""
Compare a Docker pipeline run (reports_orig_with_phi_predictions.jsonl) with the
evaluation predictions in the cases file. Counts only.

Internal test set: are the predictions identical to Table 2's run?
External test set: entity-level P/R/F1 and token-coverage detection recall.

Usage (PowerShell, from the training repo root):
    python evaluation\\compare_docker_runs.py --run <home>\\released_model_run `
        --input <home>\\Documents\\GitHub\\GHMSCHRFT-training\\evaluation\\readerstudy\\output\\docker_input.jsonl
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "readerstudy"))
from prepare_readerstudy import align_tokens_to_text, char_spans_to_bio

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")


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


def norm(sp, collapse_rapport):
    return {(s, e, ("RAPPORT_ID" if collapse_rapport and t.startswith("RAPPORT_ID") else t)) for s, e, t in sp}


def score(pairs, collapse):
    tp = fp = n = det = left = 0
    for toks, gold, pred in pairs:
        G, P = norm(spans(gold), collapse), norm(spans(pred), collapse)
        tp += len(G & P); fp += len(P - G); n += len(G)
        for s, e, _ in G:
            det += all(x != "O" for x in pred[s:e])
            left += any(pred[k] == "O" and not re.fullmatch(r"\W+", toks[k]) for k in range(s, e))
    P_, R = tp / (tp + fp), tp / n
    return dict(spans=n, precision=round(P_, 3), recall=round(R, 3), f1=round(2 * P_ * R / (P_ + R), 3),
                det_recall=round(det / n, 4), missed_det=n - det, word_left=left)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    a = ap.parse_args()
    cs = json.load(open(CASES, encoding="utf-8"))
    txt = {json.loads(l)["uid"]: json.loads(l)["text"] for l in open(a.input, encoding="utf-8") if l.strip()}
    run = {json.loads(l)["uid"]: json.loads(l)["label"] for l in open(a.run / "reports_orig_with_phi_predictions.jsonl", encoding="utf-8") if l.strip()}
    for sub, name in (("main", "internal"), ("jbz", "external")):
        pairs_run, pairs_eval = [], []
        same_rep = diff_tok = ntok = 0
        for c in cs[sub]:
            toks = c["text_parts"]
            pred = char_spans_to_bio(toks, run[c["uid"]], align_tokens_to_text(toks, txt[c["uid"]]))
            ev = c["named_entity_recognition"]
            d = sum((x == "O") != (y == "O") for x, y in zip(pred, ev))
            diff_tok += d; ntok += len(toks); same_rep += d == 0
            pairs_run.append((toks, c["named_entity_recognition_target"], pred))
            pairs_eval.append((toks, c["named_entity_recognition_target"], ev))
        print(f"{name}: {len(cs[sub])} reports; reports with identical PHI/non-PHI decisions to the cases file: {same_rep}; "
              f"tokens that differ: {diff_tok} of {ntok}")
        print(f"   this run   : {score(pairs_run, sub == 'main')}")
        print(f"   cases file : {score(pairs_eval, sub == 'main')}")


if __name__ == "__main__":
    main()
