"""
Local review sheet for two reviewer points that need a human reading the text.

Part A (R2.4/R3.14): every gold PERSOON span that GHMSCHRFT left fully or partly
untagged. Mark whose name it is: patient, relative, staff, ...
Part B (R3.26): every predicted span that overlaps no gold PHI span. Mark what
the replacement destroys: nothing of clinical value, or which kind of content.

THE HTML CONTAINS REPORT TEXT. It is written to local_review/ (gitignored),
needs no internet, and must stay on this machine. Items carry only a number.
The number-to-report key is written next to it and also stays local.
When done, press "Save answers": this downloads answers.json, which holds
only item numbers and choices. summarise_review.py turns it into counts.

Usage (PowerShell, from the training repo root):
    python evaluation\\annotation_audit\\make_review_sheet.py
"""
import html, json, re
from pathlib import Path

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
OUT = Path("local_review")
CONTEXT = 40  # words either side

NAME_CHOICES = ["patient", "relative or other private person", "clinician or staff",
                "not a name (gold error)", "unsure"]
FP_CHOICES = ["actually PHI (gold missed it)", "not PHI, nothing clinical lost",
              "diagnosis or finding changed", "medication changed", "anatomy changed",
              "treatment or procedure changed", "measurement or clinical date changed",
              "other clinical content changed", "unsure"]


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


def punct(w):
    return re.fullmatch(r"\W+", w) is not None


def snippet(toks, s, e, gold, pred):
    a, b = max(0, s - CONTEXT), min(len(toks), e + CONTEXT)
    parts = []
    for k in range(a, b):
        w = html.escape(toks[k])
        cls = []
        if s <= k < e: cls.append("focus")
        if gold[k] != "O": cls.append("gold")
        if pred[k] != "O": cls.append("pred")
        parts.append(f'<span class="{" ".join(cls)}">{w}</span>' if cls else w)
    return ("… " if a > 0 else "") + " ".join(parts) + (" …" if b < len(toks) else "")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--subsets", default="main,jbz")
    ap.add_argument("--skip-answered", nargs=2, metavar=("OLD_CASES", "ANSWERS"), default=None,
                    help="skip items already answered in an earlier sheet built from OLD_CASES")
    ap.add_argument("--name", default="review")
    a = ap.parse_args()
    done = set()
    if a.skip_answered:
        old_items, _ = collect(json.load(open(a.skip_answered[0], encoding="utf-8")), ("main", "jbz"))
        ans = json.load(open(a.skip_answered[1], encoding="utf-8"))
        done = {it[5] for n, it in enumerate(old_items, 1) if f"i{n}" in ans}
    cs = json.load(open(a.cases, encoding="utf-8"))
    items, key = collect(cs, a.subsets.split(","))
    keep = [i for i, it in enumerate(items) if it[5] not in done]
    items = [items[i] for i in keep]; key = [key[i] for i in keep]
    write(items, key, a.name)


def collect(cs, subsets):
    items, key = [], []
    for sub in subsets:
        for c in cs[sub]:
            toks, g, p = c["text_parts"], c["named_entity_recognition_target"], c["named_entity_recognition"]
            for s, e, t in spans(g):
                if t != "PERSOON": continue
                left = [k for k in range(s, e) if p[k] == "O" and not punct(toks[k])]
                if not left: continue
                kind = "fully missed" if len(left) == len([k for k in range(s, e) if not punct(toks[k])]) else "partly missed"
                items.append(("A", sub, kind, t, snippet(toks, s, e, g, p), ("A", sub, c["uid"], s, e)))
                key.append({"subset": sub, "uid": c["uid"], "start": s, "end": e})
            for s, e, t in spans(p):
                if any(g[k] != "O" for k in range(s, e)): continue
                items.append(("B", sub, "no gold overlap", t, snippet(toks, s, e, g, p), ("B", sub, c["uid"], s, e)))
                key.append({"subset": sub, "uid": c["uid"], "start": s, "end": e})
    return items, key


def write(items, key, name):
    OUT.mkdir(exist_ok=True)
    rows = []
    for n, (part, sub, kind, tag, snip, _id) in enumerate(items, 1):
        choices = NAME_CHOICES if part == "A" else FP_CHOICES
        opts = "".join(f'<label><input type="radio" name="i{n}" value="{html.escape(ch)}"> {html.escape(ch)}</label>'
                       for ch in choices)
        place = "internal" if sub == "main" else "external (JBZ)"
        rows.append(f'<div class="item part{part}" id="i{n}"><div class="meta">#{n} · part {part} · {place} · '
                    f'{kind} · tag {html.escape(tag)}</div><div class="text">{snip}</div>'
                    f'<div class="opts">{opts}</div></div>')
    nA = sum(1 for i in items if i[0] == "A"); nB = len(items) - nA
    page = f"""<!doctype html><meta charset="utf-8"><title>{name}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}}
.item{{border:1px solid #ccc;border-radius:6px;padding:.8rem;margin:1rem 0}}
.item.done{{border-color:#2a2;background:#f4fbf4}}
.meta{{font-size:.8rem;color:#555;margin-bottom:.4rem}}
.text{{margin-bottom:.5rem}}
.focus{{background:#ffe08a;font-weight:600}}
.gold{{text-decoration:underline #36c 2px}}
.pred{{outline:1px dashed #c33}}
.opts label{{display:inline-block;margin:.15rem .8rem .15rem 0;font-size:.9rem}}
#bar{{position:sticky;top:0;background:#fff;padding:.5rem 0;border-bottom:1px solid #ddd}}
button{{font-size:1rem;padding:.3rem .8rem}}
</style>
<div id="bar"><b>GHMSCHRFT local review</b> · <span id="prog"></span> ·
<button onclick="save()">Save answers</button></div>
<p><b>Part A</b> ({nA} items): a name in the gold standard that the model left (partly) untagged.
Whose name is it?<br><b>Part B</b> ({nB} items): a span the model replaced that has no PHI in the gold standard.
What does replacing it destroy?</p>
<p>Yellow: the item. Blue underline: gold PHI. Red dashed box: model prediction.
This page contains report text. Keep it on this machine. Answers are kept in this browser while you work.</p>
{''.join(rows)}
<script>
const K="ghmschrft-"+document.title;let A={{}};try{{A=JSON.parse(localStorage.getItem(K)||"{{}}")}}catch(e){{}}
function upd(){{let n=0;document.querySelectorAll(".item").forEach(d=>{{const v=A[d.id];if(v){{n++;d.classList.add("done");
const r=d.querySelector('input[value="'+CSS.escape(v)+'"]');if(r)r.checked=true}}}});
document.getElementById("prog").textContent=n+" of {len(items)} done"}}
document.addEventListener("change",e=>{{if(e.target.type==="radio"){{A[e.target.name]=e.target.value;
try{{localStorage.setItem(K,JSON.stringify(A))}}catch(x){{}};upd()}}}});
function save(){{const b=new Blob([JSON.stringify(A,null,1)],{{type:"application/json"}});
const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="{name}-answers.json";a.click()}}
upd();
</script>"""
    (OUT / f"{name}.html").write_text(page, encoding="utf-8")
    (OUT / f"{name}_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"Part A (missed names): {nA} items, Part B (predicted spans with no gold PHI): {nB} items")
    print(f"Written {OUT / (name + '.html')} and {OUT / (name + '_key.json')} (both contain or point to report text; keep local)")


if __name__ == "__main__":
    main()
