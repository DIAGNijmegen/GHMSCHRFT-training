"""
Compare the from-scratch re-annotation of 30 JBZ reports with the JBZ gold standard,
the preliminary model's pre-tags, and GHMSCHRFT's predictions.

CMPB revision, R1.1, R2.1, R3.6, R3.7. Answers:
  1. How well does a from-scratch annotation agree with the pre-tag-corrected gold?
     (character-level kappa and span F1, as for the Radboudumc double annotation)
  2. How much PHI does the gold standard miss? Re-annotation spans that overlap no
     gold span, with a 95% interval, overall and per report type.
  3. R1's measure: GHMSCHRFT's detection of spans the preliminary model missed
     (re-annotation spans that overlap no pre-tag).
  4. GHMSCHRFT's detection recall against the re-annotation compared with
     against the gold, on the same 30 reports.

Stdout and --out get COUNTS ONLY. The span-by-span list for adjudication, which
holds report text, goes to --review (default: next to the JBZ data, outside git).
Do not paste that file anywhere.

Usage (PowerShell, from the training repo root):
    python evaluation\\annotation_audit\\compare_jbz_reannotation.py `
        --reannotation <home>\\Downloads\\<doccano-export>.zip `
        --gold D:\\orig-reports\\annotated\\jbz\\final.jsonl `
        --jbz-orig <home>\\Documents\\report_anonymizer\\JBZ_orig `
        --cases predictions\\cases_GHMSCHRFT-v1.json
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DROP = {"<OVERIG>"}


def read_jsonl(p: Path):
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        name = next(n for n in z.namelist() if n.endswith(".jsonl"))
        lines = z.read(name).decode("utf-8").splitlines()
    else:
        lines = p.read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def trim(text, s, e):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def spans(rec, text=None):
    text = text or rec["text"]
    out = []
    for s, e, t in rec.get("label", []):
        if t in DROP:
            continue
        s, e = trim(text, int(s), int(e))
        if e > s:
            out.append((s, e, t))
    return out


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def mapper(a, b):
    if a == b:
        return lambda i: i
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()

    def m(i):
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i < i2:
                return j1 + (i - i1) if tag == "equal" else j1
        return len(b)
    return m


def words(t):
    return set(re.findall(r"\w+", t[:800].lower()))


def token_spans(text, tokens):
    pos, out = 0, []
    for tok in tokens:
        i = text.find(tok, pos)
        out.append(None if i < 0 else (i, i + len(tok)))
        if i >= 0:
            pos = i + len(tok)
    return out


def detected(span, tsp, pred):
    idx = [k for k, sp in enumerate(tsp) if sp and overlaps(span, sp)]
    if not idx:
        return None
    return all(pred[k] != "O" for k in idx)


def interval(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
        return lo, hi
    except ImportError:  # Wilson score interval
        z, p = 1.96, k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
        return max(0.0, c - h), min(1.0, c + h)


def cluster_bootstrap(per_report, iters=10000, seed=42):
    """per_report: list of (k, n). 95% percentile interval of sum(k)/sum(n)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        s = [per_report[rng.randrange(len(per_report))] for _ in per_report]
        n = sum(x[1] for x in s)
        if n:
            vals.append(sum(x[0] for x in s) / n)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def kappa_binary(pairs):
    n = len(pairs)
    a = sum(1 for x, y in pairs if x == y)
    p1 = sum(x for x, _ in pairs) / n
    p2 = sum(y for _, y in pairs) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (a / n - pe) / (1 - pe) if pe < 1 else float("nan")


def span_f1(a, b, tagged):
    key = (lambda s: s) if tagged else (lambda s: s[:3])  # items are (uid, start, end, tag)
    A, B = Counter(map(key, a)), Counter(map(key, b))
    tp = sum((A & B).values())
    p = tp / max(1, sum(B.values()))
    r = tp / max(1, sum(A.values()))
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reannotation", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--jbz-orig", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("revision/jbz_reannotation"))
    ap.add_argument("--review", type=Path, default=None,
                    help="Adjudication list WITH TEXT. Default: <jbz-orig>/reannotation/review_disagreements.txt")
    args = ap.parse_args()
    review_path = args.review or args.jbz_orig / "reannotation" / "review_disagreements.txt"

    new = read_jsonl(args.reannotation)
    gold_lines = read_jsonl(args.gold)
    gold = {f"jbz-{i}": r for i, r in enumerate(gold_lines)}

    pre = []
    for p in sorted((args.jbz_orig / "output").glob("*/reports_orig_with_phi_predictions.jsonl")):
        pre += read_jsonl(p)
    pre_by_hash = {hashlib.sha256(r["text"].encode()).hexdigest(): r for r in pre}
    pre_words = [(words(r["text"]), r) for r in pre]

    cases = {}
    if args.cases:
        for c in json.load(open(args.cases, encoding="utf-8")).get("jbz", []):
            cases[c["uid"]] = c

    info = Counter()
    char_pairs = []
    all_new, all_gold = [], []
    by_type = defaultdict(Counter)
    by_tag = defaultdict(Counter)
    miss_per_report = defaultdict(list)
    det = defaultdict(Counter)
    review = []

    for r in new:
        uid, rtype, text = r["jbz_uid"], r["report_type"], r["text"]
        g = gold.get(uid)
        if g is None:
            info["reannotated_report_not_in_gold"] += 1
            continue
        info["reports"] += 1
        if g["text"] != text:
            info["gold_text_differs_from_sample_text"] += 1
            m = mapper(g["text"], text)
            gs = [(m(s), m(e), t) for s, e, t in spans(g)]
        else:
            gs = spans(g)
        ns = spans(r)

        p = pre_by_hash.get(hashlib.sha256(text.encode()).hexdigest())
        if p is not None:
            ps = spans(p)
            info["pretags_exact_text"] += 1
        else:
            w = words(text)
            sim, p = max(((len(w & pw) / max(1, len(w | pw)), pr) for pw, pr in pre_words), key=lambda x: x[0])
            if sim < 0.6:
                info["pretags_not_found"] += 1
                ps = None
            else:
                info["pretags_mapped_by_similarity"] += 1
                m = mapper(p["text"], text)
                ps = [(m(s), m(e), t) for s, e, t in spans(p)]

        # character-level binary agreement over PHI positions
        nmask = [0] * len(text)
        gmask = [0] * len(text)
        for s, e, _ in ns:
            for i in range(s, e):
                nmask[i] = 1
        for s, e, _ in gs:
            for i in range(s, min(e, len(text))):
                gmask[i] = 1
        char_pairs += list(zip(nmask, gmask))
        all_new += [(uid,) + x for x in ns]
        all_gold += [(uid,) + x for x in gs]

        new_only = [x for x in ns if not any(overlaps(x, y) for y in gs)]
        gold_only = [y for y in gs if not any(overlaps(x, y) for x in ns)]
        by_type[rtype]["new_spans"] += len(ns)
        by_type[rtype]["gold_spans"] += len(gs)
        by_type[rtype]["new_only"] += len(new_only)
        by_type[rtype]["gold_only"] += len(gold_only)
        for x in new_only:
            by_tag[x[2]]["new_only"] += 1
        for y in gold_only:
            by_tag[y[2]]["gold_only"] += 1
        miss_per_report["ALL"].append((len(new_only), len(ns)))
        miss_per_report[rtype].append((len(new_only), len(ns)))

        not_pretagged = [] if ps is None else [x for x in ns if not any(overlaps(x, y) for y in ps)]
        by_type[rtype]["new_not_in_pretags"] += len(not_pretagged)

        c = cases.get(uid)
        if c is not None:
            tsp = token_spans(text, c["text_parts"])
            if sum(1 for t in tsp if t is None):
                info["case_tokens_not_found"] += sum(1 for t in tsp if t is None)
            pred = c["named_entity_recognition"]
            for group, items in (("vs_reannotation", ns), ("vs_gold", gs), ("new_only", new_only),
                                 ("new_not_in_pretags", not_pretagged)):
                for x in items:
                    d = detected(x, tsp, pred)
                    det[group]["unaligned" if d is None else ("detected" if d else "missed")] += 1
        else:
            info["reports_without_ghmschrft_case"] += 1

        for kind, items in (("IN RE-ANNOTATION ONLY", new_only), ("IN GOLD ONLY", gold_only)):
            for s, e, t in items:
                review.append(f"{uid}\t{rtype}\t{kind}\t{t}\t{text[max(0, s - 40):s]!r} [[{text[s:e]}]] {text[e:e + 40]!r}")

    n_new = len(all_new)
    k_miss = sum(v["new_only"] for v in by_type.values())
    res = {
        "info": dict(info),
        "agreement": {
            "char_kappa_phi_vs_nonphi": round(kappa_binary(char_pairs), 4),
            "span_exact_f1_with_tag": round(span_f1(all_gold, all_new, True), 4),
            "span_exact_f1_boundaries_only": round(span_f1(all_gold, all_new, False), 4),
        },
        "by_type": {t: dict(c) for t, c in by_type.items()},
        "by_tag": {t: dict(c) for t, c in by_tag.items()},
        "gold_miss_rate": {
            "new_only": k_miss, "new_spans": n_new,
            "rate": k_miss / n_new if n_new else None,
            "binomial_95": interval(k_miss, n_new),
            "report_bootstrap_95": cluster_bootstrap(miss_per_report["ALL"]) if n_new else None,
        },
        "ghmschrft_detection": {g: dict(c) for g, c in det.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("uid\ttype\twhere\ttag\tcontext\n" + "\n".join(review) + "\n", encoding="utf-8")

    L = ["== Checks"] + [f"  {k}: {v}" for k, v in sorted(info.items())]
    a = res["agreement"]
    L += ["", f"== Agreement, re-annotation against gold ({info['reports']} reports)",
          f"  character-level kappa (PHI vs not): {a['char_kappa_phi_vs_nonphi']}",
          f"  span F1, exact boundaries and tag:  {a['span_exact_f1_with_tag']}",
          f"  span F1, exact boundaries only:     {a['span_exact_f1_boundaries_only']}",
          "", f"  {'type':<12}{'new':>6}{'gold':>6}{'new only':>10}{'gold only':>11}{'not pre-tagged':>16}"]
    for t, c in sorted(by_type.items()):
        L.append(f"  {t:<12}{c['new_spans']:>6}{c['gold_spans']:>6}{c['new_only']:>10}{c['gold_only']:>11}{c['new_not_in_pretags']:>16}")
    gm = res["gold_miss_rate"]
    if n_new:
        lo, hi = gm["binomial_95"]
        blo, bhi = gm["report_bootstrap_95"]
        L += ["", "== PHI in the re-annotation that the gold standard lacks (before adjudication)",
              f"  {k_miss} of {n_new} spans = {100 * gm['rate']:.1f}%   binomial 95% {100 * lo:.1f} to {100 * hi:.1f}%"
              f"   report bootstrap 95% {100 * blo:.1f} to {100 * bhi:.1f}%"]
        if by_tag:
            L.append("  by tag: " + ", ".join(f"{t} new-only {c['new_only']} / gold-only {c['gold_only']}"
                                              for t, c in sorted(by_tag.items())))
    if det:
        L += ["", f"== GHMSCHRFT token-coverage detection on these {info['reports']} reports (cases-file predictions)"]
        for g in ("vs_gold", "vs_reannotation", "new_not_in_pretags", "new_only"):
            c = det.get(g, Counter())
            n = c["detected"] + c["missed"]
            if n:
                L.append(f"  {g:<22}{c['detected']:>5} / {n:<5} = {c['detected'] / n:.3f}   unaligned {c['unaligned']}")
    L += ["", f"Counts saved to {args.out / 'comparison.json'}",
          f"Span list for adjudication (CONTAINS TEXT, do not paste): {review_path}"]
    rep = "\n".join(L)
    (args.out / "comparison.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
