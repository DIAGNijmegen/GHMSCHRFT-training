"""
For gold spans of chosen categories in the JBZ test set, count per run which label
the prediction gave them (and whether the boundaries were exact). Counts only.

Usage (PowerShell, from the training repo root):
    python evaluation\\jbz_label_confusion.py --runs <experiment-root>\\jbz_eval\\output --input <path\\to\\docker_input.jsonl>
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "readerstudy"))
from compare_docker_runs import spans  # noqa: E402
from prepare_readerstudy import align_tokens_to_text, char_spans_to_bio  # noqa: E402
from score_jbz_runs import CASES, NAME  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="docker_input.jsonl with the JBZ report texts")
    ap.add_argument("--tags", nargs="+", default=["PATIENTNUMMER", "PERSOON", "PERSOONAFKORTING"])
    ap.add_argument("--out", type=Path, default=Path("revision/revision_runs/jbz_label_confusion.txt"))
    a = ap.parse_args()
    cases = json.load(open(CASES, encoding="utf-8"))["jbz"]
    txt = {json.loads(l)["uid"]: json.loads(l)["text"] for l in open(a.input, encoding="utf-8") if l.strip()}
    L = []
    for d in sorted(p for p in a.runs.iterdir() if p.is_dir() and NAME.match(p.name)):
        f = d / "reports_orig_with_phi_predictions.jsonl"
        if not f.exists():
            continue
        run = {json.loads(l)["uid"]: json.loads(l)["label"] for l in open(f, encoding="utf-8") if l.strip()}
        res = {t: Counter() for t in a.tags}
        for c in cases:
            toks = c["text_parts"]
            pred = [t.replace("<", "").replace(">", "") for t in
                    char_spans_to_bio(toks, run[c["uid"]], align_tokens_to_text(toks, txt[c["uid"]]))]
            gold = [t.replace("<", "").replace(">", "") for t in c["named_entity_recognition_target"]]
            P = {(s, e): t for s, e, t in spans(pred)}
            for s, e, t in spans(gold):
                if t not in res:
                    continue
                labs = {x[2:] for x in pred[s:e] if x != "O"}
                if not labs:
                    res[t]["missed"] += 1
                elif (s, e) in P:
                    res[t][("exact " if P[(s, e)] == t else "exact as ") + ("" if P[(s, e)] == t else P[(s, e)])] += 1
                else:
                    res[t]["boundary, labels " + "/".join(sorted(labs))] += 1
        for t in a.tags:
            L.append(f"{d.name:<22}{t:<18}" + "; ".join(f"{k.strip()}: {v}" for k, v in res[t].most_common()))
        L.append("")
    a.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
