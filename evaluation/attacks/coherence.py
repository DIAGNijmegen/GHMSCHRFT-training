"""
What independent surrogates do to coherence within a report (reviewer 3.21). Counts only.
  - identifiers whose exact string occurs more than once in a report (their surrogates differ)
  - for dates replaced by the pipeline: how often the order of two dates is reversed
"""
import argparse, itertools, json, re
from collections import Counter
from datetime import date
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from output_map import build, spans, load_jsonl

NUM = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\s*$")


def parse(s):
    m = NUM.match(s)
    if not m: return None
    d, mth, y = map(int, m.groups())
    if y < 100: y += 2000 if y < 50 else 1900
    try: return date(y, mth, d)
    except ValueError: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=Path("predictions/cases_GHMSCHRFT-v1.json"))
    a = ap.parse_args()
    cs = json.load(open(a.cases, encoding="utf-8"))
    rep = Counter(); tot = Counter()
    for sub in ("main", "jbz"):
        for c in cs[sub]:
            seen = Counter((t, " ".join(c["text_parts"][s:e]).lower()) for s, e, t in spans(c["named_entity_recognition_target"]))
            tot["reports"] += 1; tot["spans"] += sum(seen.values())
            r = sum(v for v in seen.values() if v > 1)
            rep["spans in a repeated identifier"] += r; rep["reports with a repeated identifier"] += r > 0
            for (t, _), v in seen.items():
                if v > 1: rep[f"repeated {t.strip('<>')}"] += v
    print(dict(tot)); print({k: v for k, v in rep.most_common(8)})
    orig = load_jsonl(a.run / "reports_orig_with_phi_predictions.jsonl")
    pairs = Counter(); rep_dates = Counter()
    for d in build(a.run, a.cases):
        o = orig[d["uid"]]
        pred = sorted((s, e, t) for s, e, t in o["label"])
        if len(pred) != len(d["surrogates"]): pairs["skipped"] += 1; continue
        ds = []
        for (s, e, t), (ss, se) in zip(pred, d["surrogates"]):
            if "DATUM" not in t: continue
            po, pn = parse(o["text"][s:e]), parse(d["text"][ss:se])
            if po and pn: ds.append((po, pn))
        if len(ds) >= 2: rep_dates["reports with 2+ parsed dates"] += 1
        for (o1, n1), (o2, n2) in itertools.combinations(ds, 2):
            if o1 == o2:
                pairs["same original date"] += 1; pairs["same date, same surrogate"] += n1 == n2; continue
            pairs["pairs"] += 1; pairs["order reversed"] += (o1 < o2) != (n1 < n2)
    print(dict(rep_dates), dict(pairs))


if __name__ == "__main__":
    main()
