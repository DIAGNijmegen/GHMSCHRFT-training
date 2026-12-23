"""
Pooled random-selection null and power for the reader study (CMPB revision, R1.5, R3.23).

simulate_random_baseline.py compares each reader with random selection separately.
This script adds two things, under the same per-document model (each reader's
annotations per report are drawn at random from that report's leaked spans
plus surrogates):

  1. A pooled test: are the five readers TOGETHER better than random selection?
     The statistic is the sum of residual spans found over readers, compared with
     the same sum under the null. One-sided p = P(null >= observed).
  2. Power: how much better than chance would a reader have to be before this
     design detects it? Leaked spans are given weight w relative to surrogates
     (w = 1 is chance; w = 5 means a leaked span is five times as likely to be
     picked as a surrogate). For each reader, and for the pool, the script reports
     the smallest w with 80% power at one-sided alpha 0.05, and the reader
     precision that w implies.

Prints counts and rates only.

Usage (PowerShell, from GHMSCHRFT-training-DIAG, data in the original checkout):
    $out = "<home>\\Documents\\GitHub\\GHMSCHRFT-training\\evaluation\\readerstudy\\output"
    python evaluation\\readerstudy\\pooled_random_baseline.py --output-dir $out `
        --annotations (Get-ChildItem "$out\\reader_annotations\\results_*.jsonl").FullName
Files whose name contains "llm" are skipped (the LLM-reader pilot is not a human reader).
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_readers import EXCLUDED_CASES, EXCLUDED_SPANS, OUTPUT_DIR, load_jsonl, spans_overlap
from simulate_random_baseline import count_predicted_spans, locate_leaked_hips_spans

WEIGHTS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30]


def draw(n, L, S, w, rng):
    """Draw min(n, L+S) items without replacement; leaked items have weight w. Returns leaked hits."""
    hits, l, s = 0, L, S
    for _ in range(min(n, L + S)):
        p = w * l / (w * l + s) if (l or s) else 0
        if rng.random() < p:
            hits += 1
            l -= 1
        else:
            s -= 1
    return hits


def simulate(readers, L_n, S_n, w, iters, rng):
    """Returns list of per-iteration tuples: (per-reader TPs..., pooled TP)."""
    out = []
    for _ in range(iters):
        tps = []
        for r in readers:
            tp = 0
            for idx, n in r["n_per_case"].items():
                L, S = L_n.get(idx, 0), S_n.get(idx, 0)
                if n and (L + S):
                    tp += draw(n, L, S, w, rng)
            tps.append(tp)
        out.append(tuple(tps) + (sum(tps),))
    return out


def crit_value(null_vals, alpha=0.05):
    """Smallest c with P(null >= c) <= alpha."""
    n = len(null_vals)
    for c in range(0, max(null_vals) + 2):
        if sum(1 for v in null_vals if v >= c) / n <= alpha:
            return c
    return max(null_vals) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", nargs="+", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--n-null", type=int, default=10_000)
    ap.add_argument("--n-power", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    truth = load_jsonl(args.output_dir / "reader_cases.jsonl")
    errors = load_jsonl(args.output_dir / "errors_only_annotations.jsonl")
    hips = load_jsonl(args.output_dir / "doccano_for_readers.jsonl")

    # Same exclusions as evaluate_readers.py and simulate_random_baseline.py
    for idx in EXCLUDED_CASES:
        if idx in truth:
            truth[idx] = {**truth[idx], "has_error": False}
        if idx in errors:
            errors[idx] = {**errors[idx], "has_error": False, "label": []}
    for idx, drop in EXCLUDED_SPANS.items():
        if idx not in errors:
            continue
        drop = set(map(tuple, drop))
        rec = errors[idx]
        kept = [l for l in rec["label"] if (l[0], l[1]) not in drop]
        has = any(l[2] == "GOLD" for l in kept)
        errors[idx] = {**rec, "label": kept, "has_error": has}
        if idx in truth and not has:
            truth[idx] = {**truth[idx], "has_error": False}

    S_n = {idx: count_predicted_spans(r["named_entity_recognition"]) for idx, r in truth.items()}
    L_spans = locate_leaked_hips_spans(errors, hips)
    L_n = {idx: len(v) for idx, v in L_spans.items()}
    total_L, total_S = sum(L_n.values()), sum(S_n.values())

    readers = []
    for f in args.annotations:
        if "llm" in f.name.lower():
            continue
        ann = load_jsonl(f)
        tp = 0
        for idx, leaked in L_spans.items():
            rs = [(s, e) for s, e, _ in ann.get(idx, {}).get("label", [])]
            tp += sum(1 for ls, le in leaked if any(spans_overlap(a, b, ls, le) for a, b in rs))
        n_per_case = {idx: len(r.get("label", [])) for idx, r in ann.items()}
        readers.append({"name": f.stem, "tp": tp, "n": sum(n_per_case.values()), "n_per_case": n_per_case})

    rng = random.Random(args.seed)
    print(f"Leaked spans L = {total_L}, surrogates S = {total_S}, chance precision L/(L+S) = {total_L / (total_L + total_S):.3f}")
    print(f"Readers: {len(readers)} (files containing 'llm' skipped)\n")

    null = simulate(readers, L_n, S_n, 1.0, args.n_null, rng)
    k = len(readers)
    obs_pool = sum(r["tp"] for r in readers)
    print(f"{'reader':<22}{'ann':>6}{'found':>7}{'null mean':>11}{'null 95%':>11}{'p (>=obs)':>11}")
    crit = []
    for i, r in enumerate(readers):
        col = [v[i] for v in null]
        col_sorted = sorted(col)
        p = sum(1 for v in col if v >= r["tp"]) / len(col)
        c = crit_value(col)
        crit.append(c)
        lo, hi = col_sorted[int(0.025 * len(col))], col_sorted[int(0.975 * len(col)) - 1]
        print(f"{r['name']:<22}{r['n']:>6}{r['tp']:>7}{sum(col) / len(col):>11.2f}{f'{lo}-{hi}':>11}{p:>11.4f}")
    pool = [v[k] for v in null]
    ps = sorted(pool)
    p_pool = sum(1 for v in pool if v >= obs_pool) / len(pool)
    crit_pool = crit_value(pool)
    print(f"{'POOLED (sum)':<22}{sum(r['n'] for r in readers):>6}{obs_pool:>7}{sum(pool) / len(pool):>11.2f}"
          f"{f'{ps[int(0.025 * len(ps))]}-{ps[int(0.975 * len(ps)) - 1]}':>11}{p_pool:>11.4f}")

    print("\nPower (one-sided alpha 0.05): smallest weight w on leaked spans with >= 80% power,")
    print("and the precision a reader with that w would reach on average.")
    found = {}
    for w in WEIGHTS:
        alt = simulate(readers, L_n, S_n, w, args.n_power, rng)
        for i, r in enumerate(readers + [{"name": "POOLED", "n": sum(x["n"] for x in readers)}]):
            if r["name"] in found:
                continue
            col = [v[i] for v in alt]
            c = crit[i] if i < k else crit_pool
            power = sum(1 for v in col if v >= c) / len(col)
            if power >= 0.8:
                found[r["name"]] = (w, sum(col) / len(col) / r["n"] if r["n"] else float("nan"), power)
    for r in [x["name"] for x in readers] + ["POOLED"]:
        if r in found:
            w, prec, pw = found[r]
            print(f"  {r:<22} w = {w:<5} implied precision {prec:.3f}  (power {pw:.2f})")
        else:
            print(f"  {r:<22} not reached up to w = {WEIGHTS[-1]}")


if __name__ == "__main__":
    main()
