"""
Recall near sliding-window edges (reviewer 3.13). Counts only.

Inference joins a report's words with spaces and splits the subword sequence
into windows of 510 tokens that overlap by 256 (stride = max_length // 2).
For every gold span we compute its subword position and, over the windows that
contain it, the best context: the largest distance (in subwords) to the nearer
window edge. Both window anchorings (from the start, from the end) are tried,
because the tokenizer truncates from the left.

Usage (PowerShell, from the training repo root):
    python evaluation\\window_edges.py --tokenizer <home>\\GHMSCHRFT-v1-model\\tokenizer.json
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
from tokenizers import Tokenizer

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
L, OVERLAP = 510, 256
STEP = L - OVERLAP


def spans(tags):
    out, cur = [], None
    for i, t in enumerate(tags):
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


def windows(n, anchor):
    if n <= L: return [(0, n)]
    starts = list(range(0, n - L + 1, STEP))
    if starts[-1] + L < n: starts.append(n - L)
    if anchor == "end": starts = [n - L - s for s in starts]
    return [(s, s + L) for s in starts]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", type=Path, default=Path("revision/window_edges"))
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    tok.no_truncation(); tok.no_padding()
    cs = json.load(open(CASES, encoding="utf-8"))
    lines, J = [], {}
    bins = [(0, 32, "< 32"), (32, 64, "32-63"), (64, 128, "64-127"), (128, 10**9, ">= 128")]
    for sub, name in (("main", "internal test"), ("jbz", "external test")):
        lens = []; res = {anc: defaultdict(Counter) for anc in ("start", "end")}
        single = Counter()
        for c in cs[sub]:
            words = c["text_parts"]; text = " ".join(words)
            enc = tok.encode(text, add_special_tokens=False)
            # word index -> subword indices
            starts, pos = [], 0
            for w in words: starts.append(pos); pos += len(w) + 1
            w2s = defaultdict(list); wi = 0
            for si, (cs_, ce) in enumerate(enc.offsets):
                while wi + 1 < len(starts) and starts[wi + 1] <= cs_: wi += 1
                w2s[wi].append(si)
            n = len(enc.ids); lens.append(n)
            pred = c["named_entity_recognition"]
            for s, e, t in spans(c["named_entity_recognition_target"]):
                sub_ids = [x for w in range(s, e) for x in w2s.get(w, [])]
                if not sub_ids: continue
                lo, hi = min(sub_ids), max(sub_ids) + 1
                det = all(x != "O" for x in pred[s:e])
                if n <= L:
                    single["n"] += 1; single["det"] += det; continue
                for anc in ("start", "end"):
                    best = -1
                    for ws, we in windows(n, anc):
                        if ws <= lo and hi <= we:
                            # document start/end are not window edges
                            dl = lo - ws if ws > 0 else 10**9
                            dr = we - hi if we < n else 10**9
                            best = max(best, min(dl, dr))
                    lab = "split by every window" if best < 0 else next(l for a_, b_, l in bins if a_ <= best < b_)
                    res[anc][lab]["n"] += 1; res[anc][lab]["det"] += det
        nmulti = sum(1 for x in lens if x > L)
        lines.append(f"{name}: {len(lens)} reports, {nmulti} longer than {L} subwords (max {max(lens)})")
        lines.append(f"  spans in single-window reports: {single['n']}, detection recall {single['det']/single['n']:.3f}")
        J[name] = {"reports": len(lens), "multi_window_reports": nmulti, "single": dict(single), "multi": {}}
        for anc in ("start", "end"):
            lines.append(f"  multi-window reports, windows anchored at the {anc}; best context to the nearer window edge:")
            for lab in [b[2] for b in bins] + ["split by every window"]:
                k = res[anc][lab]
                if k["n"]: lines.append(f"    {lab:<22} spans {k['n']:>5}  detection recall {k['det']/k['n']:.3f}")
            J[name]["multi"][anc] = {l: dict(v) for l, v in res[anc].items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "window_edges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.out / "window_edges.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
