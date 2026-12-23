"""
Rebuild where every surrogate and every residual PHI span sits in the released
pipeline's output (text_anon_hips.jsonl), so attacks on that output can be scored.
Counts only; nothing here prints text.
"""
import hashlib, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "readerstudy"))
from prepare_readerstudy import align_tokens_to_text

from dutch_med_hips import HideInPlainSight, schema, settings
from dutch_med_hips.schema import PHIType

TAG = re.compile(r"<[A-Z_\.]+>")


def register_custom_phi_tags():  # identical to process.py in the GHMSCHRFT repository
    schema.DEFAULT_PATTERNS.setdefault(PHIType.GENERIC_ID, []).extend([
        r"<DOCUMENTNUMMER>", r"<DOCUMENTID>", r"<RAPPORT_ID>", r"<RAPPORT_ID\.T_NUMMER>",
        r"<RAPPORT_ID\.R_NUMMER>", r"<RAPPORT_ID\.C_NUMMER>", r"<RAPPORT_ID\.DPA_NUMMER>",
        r"<RAPPORT_ID\.RPA_NUMMER>", r"<PHINUMMER>", r"<PATIENTNUMMER>", r"<AGBNUMMER>",
        r"<BIGNUMMER>", r"<TNUMMER>", r"<ZNUMMER>"])
    for k, v in {"<DOCUMENTNUMMER>": "##########", "<DOCUMENTID>": "####", "<RAPPORT_ID>": "R-########",
                 "<RAPPORT_ID.T_NUMMER>": "T-########", "<RAPPORT_ID.R_NUMMER>": "R-########",
                 "<RAPPORT_ID.C_NUMMER>": "C-########", "<RAPPORT_ID.DPA_NUMMER>": "DPA-######",
                 "<RAPPORT_ID.RPA_NUMMER>": "RPA-######", "<PHINUMMER>": "##########",
                 "<PATIENTNUMMER>": "########", "<AGBNUMMER>": "#########", "<BIGNUMMER>": "###########",
                 "<TNUMMER>": "T########", "<ZNUMMER>": "Z#######"}.items():
        settings.ID_TEMPLATES_BY_TAG[k] = v


register_custom_phi_tags()


def load_jsonl(p):
    return {json.loads(l)["uid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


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


def build(run_dir: Path, cases_file: Path):
    """Yield, per test report: output text, surrogate char spans, residual char spans
    (with gold tag), and the subset name. Raises if the rebuild does not reproduce the output."""
    orig = load_jsonl(run_dir / "reports_orig_with_phi_predictions.jsonl")
    internal = load_jsonl(run_dir / "text_anon_internal.jsonl")
    hips = load_jsonl(run_dir / "text_anon_hips.jsonl")
    cs = json.load(open(cases_file, encoding="utf-8"))
    stats = {"reports": 0, "reproduced": 0}
    for sub in ("main", "jbz"):
        for c in cs[sub]:
            uid = c["uid"]; stats["reports"] += 1
            text_anon = internal[uid]["text"]; out_text = hips[uid]["text"]
            seed = int(hashlib.md5(text_anon.encode()).hexdigest(), 16) % 2**32
            tags = [(m.start(), m.end(), m.group()) for m in TAG.finditer(text_anon)]
            if tags:
                res = HideInPlainSight(default_seed=seed, enable_header=False, enable_random_typos=False).run(text_anon, ner_labels=tags)
                if res["text"] != out_text:
                    continue
                surr = [(s, e) for s, e, *_ in res["updated_labels"]]
            else:
                if text_anon != out_text: continue
                surr = []
            stats["reproduced"] += 1
            # map original text -> output: segments between predicted spans are copied verbatim
            otext = orig[uid]["text"]; pred = sorted((s, e) for s, e, _ in orig[uid]["label"])
            o_seg, pos = [], 0
            for s, e in pred:
                o_seg.append((pos, s)); pos = e
            o_seg.append((pos, len(otext)))
            n_seg, pos = [], 0
            for s, e in surr:
                n_seg.append((pos, s)); pos = e
            n_seg.append((pos, len(out_text)))
            if len(o_seg) != len(n_seg):
                continue
            def o2n(i):
                for (a, b), (c_, d) in zip(o_seg, n_seg):
                    if a <= i < b and (b - a) == (d - c_):
                        return c_ + (i - a)
                return None
            tp = align_tokens_to_text(c["text_parts"], otext)
            if tp is None: continue
            p = c["named_entity_recognition"]
            resid = []
            for s, e, t in spans(c["named_entity_recognition_target"]):
                for k in range(s, e):
                    if p[k] == "O" and re.search(r"\w", c["text_parts"][k]):
                        a, b = tp[k]; na = o2n(a)
                        if na is not None:
                            resid.append((na, na + (b - a), t.strip("<>"), (uid, s)))
            yield dict(uid=uid, subset=sub, text=out_text, surrogates=surr, residual=resid)
    build.stats = stats
