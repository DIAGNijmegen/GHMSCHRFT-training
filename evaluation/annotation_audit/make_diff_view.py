"""
Local HTML overview of the JBZ re-annotation against the gold standard.

Every report is shown in full, with:
  green   marked in both the re-annotation and the gold
  orange  only in the re-annotation (candidate PHI the gold lacks)
  blue    only in the gold
  red underline   annotated somewhere, but GHMSCHRFT left it untagged
  dotted outline  the preliminary model pre-tagged it
Hover over a marked piece to see the tags from each source.

THE HTML CONTAINS REPORT TEXT. It is written next to the JBZ data (outside git),
needs no internet, and must stay on this machine. Open it by double-clicking.

Usage (PowerShell, from the training repo root), same arguments as the comparison:
    python evaluation\\annotation_audit\\make_diff_view.py `
        --reannotation <home>\\Downloads\\<doccano-export>.zip `
        --gold D:\\orig-reports\\annotated\\jbz\\final.jsonl `
        --jbz-orig <home>\\Documents\\report_anonymizer\\JBZ_orig `
        --cases predictions\\cases_GHMSCHRFT-v1.json
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

from compare_jbz_reannotation import mapper, overlaps, read_jsonl, spans, token_spans, words

CSS = """
body{font-family:system-ui,Segoe UI,sans-serif;margin:24px;max-width:1100px;color:#222}
h1{font-size:20px} .legend span{display:inline-block;margin-right:14px;padding:1px 6px;border-radius:3px}
.card{border:1px solid #ccc;border-radius:6px;margin:18px 0;padding:10px 14px}
.card h2{font-size:15px;margin:0 0 6px} .meta{color:#666;font-size:13px;margin-bottom:8px}
.txt{white-space:pre-wrap;font-family:Consolas,monospace;font-size:13px;line-height:1.7}
.both{background:#c8ecc8} .new{background:#ffc98a} .gold{background:#b9d3f5}
.miss{text-decoration:underline wavy #d00;text-decoration-thickness:2px}
.pre{outline:1px dotted #555;outline-offset:1px}
table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ddd;padding:3px 8px;text-align:left}
.ctrl{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee;z-index:1}
.hide{display:none}
"""

JS = """
function apply(){
  const only=document.getElementById('only').checked, t=document.getElementById('type').value;
  document.querySelectorAll('.card').forEach(c=>{
    const ok=(!only||c.dataset.diff==='1')&&(t==='all'||c.dataset.type===t);
    c.classList.toggle('hide',!ok);});
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reannotation", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--jbz-orig", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--html", type=Path, default=None,
                    help="Default: <jbz-orig>/reannotation/review_diff.html")
    args = ap.parse_args()
    out = args.html or args.jbz_orig / "reannotation" / "review_diff.html"

    new = read_jsonl(args.reannotation)
    gold = {f"jbz-{i}": r for i, r in enumerate(read_jsonl(args.gold))}
    pre = []
    for p in sorted((args.jbz_orig / "output").glob("*/reports_orig_with_phi_predictions.jsonl")):
        pre += read_jsonl(p)
    pre_by_hash = {hashlib.sha256(r["text"].encode()).hexdigest(): r for r in pre}
    pre_words = [(words(r["text"]), r) for r in pre]
    cases = {}
    if args.cases:
        cases = {c["uid"]: c for c in json.load(open(args.cases, encoding="utf-8")).get("jbz", [])}

    cards, rows = [], []
    for r in sorted(new, key=lambda x: (x["report_type"], int(x["jbz_uid"].split("-")[1]))):
        uid, rtype, text = r["jbz_uid"], r["report_type"], r["text"]
        g = gold[uid]
        m = (lambda i: i) if g["text"] == text else mapper(g["text"], text)
        gs = [(m(s), m(e), t) for s, e, t in spans(g)]
        ns = spans(r)
        p = pre_by_hash.get(hashlib.sha256(text.encode()).hexdigest())
        if p is None:
            w = words(text)
            sim, p = max(((len(w & pw) / max(1, len(w | pw)), pr) for pw, pr in pre_words), key=lambda x: x[0])
            if sim < 0.6:
                p = None
        ps = [] if p is None else [(mp(s), mp(e), t) for mp in [mapper(p["text"], text)] for s, e, t in spans(p)]

        n = len(text)
        tag_new, tag_gold, tag_pre = [None] * n, [None] * n, [None] * n
        for arr, sp in ((tag_new, ns), (tag_gold, gs), (tag_pre, ps)):
            for s, e, t in sp:
                for i in range(max(0, s), min(e, n)):
                    arr[i] = t
        pred = [None] * n
        c = cases.get(uid)
        if c:
            for sp, lab in zip(token_spans(text, c["text_parts"]), c["named_entity_recognition"]):
                if sp:
                    for i in range(sp[0], sp[1]):
                        pred[i] = lab
        new_only = [x for x in ns if not any(overlaps(x, y) for y in gs)]
        gold_only = [y for y in gs if not any(overlaps(x, y) for x in ns)]
        model_missed = sum(1 for x in ns + gs if c and all(pred[i] in (None, "O") for i in range(x[0], min(x[1], n))))

        def state(i):
            a, b = tag_new[i] is not None, tag_gold[i] is not None
            cls = "both" if a and b else "new" if a else "gold" if b else ""
            if cls and c and (pred[i] in (None, "O")) and not text[i].isspace():
                cls += " miss"
            if tag_pre[i] is not None:
                cls += " pre"
            tip = "" if not cls else (f"re-annotation: {tag_new[i] or '-'} | gold: {tag_gold[i] or '-'} | "
                                      f"pre-tag: {tag_pre[i] or '-'} | GHMSCHRFT: {(pred[i] or '-') if c else 'n/a'}")
            return cls.strip(), tip

        parts, i = [], 0
        while i < n:
            cls, tip = state(i)
            j = i + 1
            while j < n and state(j) == (cls, tip):
                j += 1
            seg = html.escape(text[i:j])
            parts.append(f'<span class="{cls}" title="{html.escape(tip)}">{seg}</span>' if cls else seg)
            i = j
        diff = bool(new_only or gold_only)
        anchor = uid.replace("-", "_")
        cards.append(
            f'<div class="card" id="{anchor}" data-type="{rtype}" data-diff="{int(diff)}">'
            f"<h2>{uid} &middot; {rtype}</h2><div class='meta'>re-annotation {len(ns)} &middot; gold {len(gs)} &middot; "
            f"only re-annotation <b>{len(new_only)}</b> &middot; only gold <b>{len(gold_only)}</b> &middot; "
            f"annotated but not tagged by GHMSCHRFT <b>{model_missed}</b>"
            f"{'' if p is not None else ' &middot; pre-tags not found'}</div>"
            f"<div class='txt'>{''.join(parts)}</div></div>")
        if diff or model_missed:
            rows.append(f"<tr><td><a href='#{anchor}'>{uid}</a></td><td>{rtype}</td><td>{len(new_only)}</td>"
                        f"<td>{len(gold_only)}</td><td>{model_missed}</td></tr>")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>JBZ re-annotation vs gold</title>
<style>{CSS}</style><script>{JS}</script></head><body>
<h1>JBZ re-annotation against gold (local only, contains report text)</h1>
<div class="legend"><span class="both">in both</span><span class="new">only re-annotation</span>
<span class="gold">only gold</span><span class="miss">not tagged by GHMSCHRFT</span>
<span class="pre">pre-tagged</span></div>
<p>Hover over a marked piece to see the tag from each source. GHMSCHRFT tags come from the cases file.</p>
<table><tr><th>report</th><th>type</th><th>only re-annotation</th><th>only gold</th><th>not tagged by GHMSCHRFT</th></tr>
{''.join(rows)}</table>
<div class="ctrl"><label><input type="checkbox" id="only" checked onchange="apply()"> only reports with differences</label>
&nbsp; type <select id="type" onchange="apply()"><option>all</option><option>radiology</option>
<option>pathology</option><option>SEH</option></select></div>
{''.join(cards)}
<script>apply()</script></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out} ({len(cards)} reports, {len(rows)} with differences or model misses).")
    print("It contains report text: open it locally, do not share or upload it.")


if __name__ == "__main__":
    main()
