"""
Paired bootstrap for the difference between GHMSCHRFT and each comparator
(reviewer 3.18). Counts only.

Reports are resampled with replacement, the same reports for every system in
each iteration, and the difference GHMSCHRFT minus comparator is computed for
  - compiled-category detection recall (Table 2B), and
  - detection precision (a predicted span counts as correct when it overlaps
    any gold PHI span; Supplementary baseline-precision section).
Gives the observed difference, its 95% percentile interval, and the share of
iterations in which the comparator was at least as good (one-sided p).

Usage (from the training repo root):
    python evaluation/baselines/paired_bootstrap.py
"""
import json, random
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from evaluate_baselines import TAG_GROUPS, _TAG_TO_GROUP, _extract_spans

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
BASE = Path("evaluation/baselines")
SYSTEMS = {"deidentify": "deidentify_labels", "deduce": "deduce_labels",
           "rra": "rra_labels", "privacy_filter": "privacy_filter_labels"}
N_ITER, SEED = 5000, 42


def per_report(gold, pred):
    tot = det = 0
    for tag, s, e in _extract_spans(gold):
        if _TAG_TO_GROUP.get(tag) is None: continue
        tot += 1; det += all(pred[i] != "O" for i in range(s, e))
    cov = {i for _, s, e in _extract_spans(gold) for i in range(s, e)}
    ps = _extract_spans(pred)
    ov = sum(any(i in cov for i in range(s, e)) for _, s, e in ps)
    return tot, det, len(ps), ov


def main():
    cs = json.load(open(CASES, encoding="utf-8"))
    base = {n: {p["uid"]: p[k] for p in json.load(open(BASE / n / "predictions.json", encoding="utf-8"))}
            for n, k in SYSTEMS.items()}
    out = {}
    for sub, name in (("main", "internal"), ("jbz", "external")):
        cases = cs[sub]
        G = np.array([per_report(c["named_entity_recognition_target"], c["named_entity_recognition"]) for c in cases], float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(cases), (N_ITER, len(cases)))
        def stat(M, ix):
            s = M[ix].sum(axis=1) if ix.ndim == 2 else M.sum(axis=0)
            return s[..., 1] / s[..., 0], s[..., 3] / s[..., 2]
        g_rec, g_prec = stat(G, np.arange(len(cases)))
        bg_rec, bg_prec = stat(G, idx)
        print(f"{name} test set ({len(cases)} reports). GHMSCHRFT recall {g_rec:.3f}, detection precision {g_prec:.3f}")
        out[name] = {}
        for n in SYSTEMS:
            B = np.array([per_report(c["named_entity_recognition_target"], base[n][c["uid"]]) for c in cases], float)
            b_rec, b_prec = stat(B, np.arange(len(cases)))
            bb_rec, bb_prec = stat(B, idx)
            res = {}
            for lab, g, b, bg, bb in (("recall", g_rec, b_rec, bg_rec, bb_rec), ("precision", g_prec, b_prec, bg_prec, bb_prec)):
                d = bg - bb
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = float((d <= 0).mean())
                res[lab] = dict(ghmschrft=round(float(g), 4), comparator=round(float(b), 4), diff=round(float(g - b), 4),
                                ci=[round(float(lo), 4), round(float(hi), 4)], p_one_sided=p)
            out[name][n] = res
            r, q = res["recall"], res["precision"]
            print(f"  vs {n:<15} recall {r['comparator']:.3f}, diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] p={r['p_one_sided']:.4f}"
                  f" | precision {q['comparator']:.3f}, diff {q['diff']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}] p={q['p_one_sided']:.4f}")
    Path("revision/paired_bootstrap").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("revision/paired_bootstrap/paired_bootstrap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
