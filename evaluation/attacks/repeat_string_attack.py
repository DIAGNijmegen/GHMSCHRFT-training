"""
Repeat-string attack on the released pipeline's output (reviewers 1.6 and 3.25).

Every detected identifier gets its own surrogate, so an attacker may expect that a
string repeated in the output is an identifier the pipeline left in place. Each
attack flags candidate strings in the output text only; flags are then scored
against the rebuilt positions of surrogates and residual PHI (output_map.py).
Counts only.

Usage (from the training repo root):
    python evaluation/attacks/repeat_string_attack.py --run <home>\\released_model_run `
        --names <diag-radiology-report-anonymizer>/src/report_anonymizer/config/names_lookup_lists.json
"""
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from output_map import build

WORD = re.compile(r"(?<![\w])[A-ZÀ-Ý][a-zà-ÿ'\-]+(?![\w])")
DATE = re.compile(r"(?<![\w])\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}(?![\w])")


def label(a, b, d):
    if any(a < e and s < b for s, e, *_ in d["residual"]): return "residual"
    if any(a < e and s < b for s, e in d["surrogates"]): return "surrogate"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--names", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=Path("predictions/cases_GHMSCHRFT-v1.json"))
    ap.add_argument("--out", type=Path, default=Path("revision/attacks"))
    a = ap.parse_args()
    nl = json.load(open(a.names, encoding="utf-8"))["person_names"]
    names = {x.lower() for x in nl["first_names"] + nl["family_names"] if len(x) >= 2}
    docs = list(build(a.run, a.cases))
    n_resid = len({r[3] for d in docs for r in d["residual"]})
    n_resid_word = len({r[3] for d in docs for r in d["residual"] if re.search(r"[A-Za-z]", d["text"][r[0]:r[1]])})
    # candidate occurrences per attack
    cand = {"name list": [], "capitalized word": [], "date": []}
    for d in docs:
        for m in WORD.finditer(d["text"]):
            cand["capitalized word"].append((d, m.start(), m.end(), m.group()))
            if m.group().lower() in names:
                cand["name list"].append((d, m.start(), m.end(), m.group()))
        for m in DATE.finditer(d["text"]):
            cand["date"].append((d, m.start(), m.end(), m.group()))
    L, J = [f"{len(docs)} reports, {sum(len(d['surrogates']) for d in docs)} surrogates, "
            f"{n_resid} residual PHI spans ({n_resid_word} containing letters)"], {}

    def score(name, occ):
        lab = Counter(); found = set()
        for d, s, e, _ in occ:
            l = label(s, e, d); lab[l] += 1
            if l == "residual":
                found |= {r[3] for r in d["residual"] if s < r[1] and r[0] < e}
        n = sum(lab.values())
        r = dict(flags=n, residual=lab["residual"], surrogate=lab["surrogate"], other=lab["other"],
                 precision=round(lab["residual"] / n, 4) if n else None, spans_found=len(found))
        J[name] = r
        L.append(f"  {name:<46} flags {n:>6}  residual {lab['residual']:>4}  surrogate {lab['surrogate']:>5}  "
                 f"other {lab['other']:>6}  precision {r['precision']}  residual spans found {len(found)}/{n_resid}")

    for k, occ in cand.items():
        score(f"{k}: every occurrence", occ)
        per_doc = Counter((id(d), w) for d, _, _, w in occ)
        score(f"{k}: repeated within report", [o for o in occ if per_doc[(id(o[0]), o[3])] >= 2])
    ndocs = defaultdict(set)
    for d, _, _, w in cand["name list"]:
        ndocs[w].add(id(d))
    score("name list: in 5 or more reports", [o for o in cand["name list"] if len(ndocs[o[3]]) >= 5])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "repeat_string_attack.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(J, open(a.out / "repeat_string_attack.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
