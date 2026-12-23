"""
Add one comparator's document-level bootstrap intervals (detection recall,
overall per subset and per compiled category for main and jbz) to a CI JSON
written by bootstrap_ci.py --save-ci. Vectorized with numpy, so it finishes
where bootstrap_ci.py with all systems is slow. Counts only.

    python evaluation/add_system_ci.py --ci predictions/bootstrap_cis_v3.json --system deidentify
"""
import argparse, json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).parent))
from bootstrap_ci import COMPILED_CATEGORIES, extract_spans, strip_angle

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
TAG2CAT = {t: c for c, ts in COMPILED_CATEGORIES.items() for t in ts}


def counts(cases, preds, cats):
    M = np.zeros((len(cases), len(cats) + 1, 2))
    for i, c in enumerate(cases):
        p = preds[c["uid"]]
        for tag, s, e in extract_spans(c["named_entity_recognition_target"]):
            cat = TAG2CAT.get(strip_angle(tag))
            if cat is None: continue
            d = all(x != "O" for x in p[s:e])
            for j in (0, cats.index(cat) + 1):
                M[i, j, 0] += 1; M[i, j, 1] += d
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci", type=Path, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--n-iterations", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ci = json.load(open(a.ci))
    data = json.load(open(CASES, encoding="utf-8"))
    preds = {r["uid"]: r[f"{a.system}_labels"] for r in json.load(open(f"evaluation/baselines/{a.system}/predictions.json"))}
    data["rumc_radiology_all"] = data["rumc_radiology"] + data["rumc_radiology_old"]
    cats = list(COMPILED_CATEGORIES)
    rng = np.random.default_rng(a.seed)
    for sub in [k for k in ci if k in data]:
        M = counts(data[sub], preds, cats)
        idx = rng.integers(0, len(M), (a.n_iterations, len(M)))
        S = M[idx].sum(axis=1)  # iterations x (1+cats) x 2
        with np.errstate(invalid="ignore", divide="ignore"):
            R = S[..., 1] / S[..., 0]
        lo, hi = np.nanpercentile(R, 2.5, axis=0), np.nanpercentile(R, 97.5, axis=0)
        ci[sub].setdefault("overall", {})[a.system] = [float(lo[0]), float(hi[0])]
        if "per_category" in ci[sub]:
            ci[sub]["per_category"][a.system] = {c: [float(lo[j + 1]), float(hi[j + 1])] for j, c in enumerate(cats)
                                                 if M[:, j + 1, 0].sum() > 0}
        print(sub, a.system, "overall", round(float(lo[0]), 3), round(float(hi[0]), 3))
    json.dump(ci, open(a.ci, "w"), indent=1)


if __name__ == "__main__":
    main()
