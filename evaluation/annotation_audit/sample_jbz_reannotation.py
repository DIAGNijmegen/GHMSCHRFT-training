"""
Draw the JBZ re-annotation sample for the CMPB revision (R1.1, R2.1, R3.6, R3.7).

Draws a seeded, stratified sample from the JBZ external test set (default 10
radiology, 10 pathology, 10 emergency care reports) and writes a Doccano import
file WITHOUT labels, so the reports can be annotated from scratch.

Report text only goes to --out, which defaults to a folder next to the JBZ data,
outside every git repository. The repository only gets sample.json, which lists
uids and report types and no text. Nothing is printed except counts.

UIDs follow prepare_testset_jbz.py: 'jbz-<line index>' in the gold file.
The report type is not stored in the gold file, so each report is matched to the
most similar report in JBZ_orig/annotated/<type>.jsonl.

Usage (PowerShell, from the training repo root):
    python evaluation\\annotation_audit\\sample_jbz_reannotation.py `
        --gold D:\\orig-reports\\annotated\\jbz\\final.jsonl `
        --jbz-orig <home>\\Documents\\report_anonymizer\\JBZ_orig

Then in Doccano: create a Sequence Labeling project, import labels.json under
Labels, import doccano_import.jsonl as JSONL (columns "text" and "label";
the label lists are empty on purpose), and annotate.
Do not open the gold file, the pre-tags or the earlier Doccano project meanwhile.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

# Full category set from the annotation guidelines, so the annotator is not limited to
# the categories that happen to occur in the JBZ gold. Gold-specific subtypes are added.
CATEGORIES = ["<ACCREDATIE_NUMMER>", "<ADRES>", "<AGBNUMMER>", "<BEDRIJF>", "<BIGNUMMER>", "<BSN>",
              "<DATUM>", "<DOCUMENTID>", "<DOCUMENTNUMMER>", "<EMAIL>", "<IBAN>", "<LEEFTIJD>",
              "<PATIENTNUMMER>", "<PERSOON>", "<PERSOONAFKORTING>", "<PHINUMMER>", "<PLAATS>",
              "<RAPPORT_ID>", "<STUDIE_NAAM>", "<TELEFOONNUMMER>", "<TIJD>", "<URL>", "<ZIEKENHUIS>"]

TYPES = {"radiology": "radiology.jsonl", "pathology": "pathology.jsonl", "SEH": "SEH.jsonl"}


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def compact(t):
    return re.sub(r"\s+", " ", t).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True,
                    help="The JBZ gold file that prepare_testset_jbz.py turned into the 340-report test set")
    ap.add_argument("--jbz-orig", type=Path, required=True)
    ap.add_argument("--n-per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None,
                    help="Where the text goes. Default: <jbz-orig>/reannotation")
    ap.add_argument("--manifest", type=Path, default=Path("revision/jbz_reannotation/sample.json"))
    args = ap.parse_args()
    out = args.out or args.jbz_orig / "reannotation"

    gold = read_jsonl(args.gold)
    print(f"Gold file: {len(gold)} reports" + ("" if len(gold) == 340 else
          "  WARNING: the external test set has 340. Is this the right file?"))

    def words(text):
        return set(re.findall(r"\w+", compact(text)[:600].lower()))

    refs = []
    for t, fn in TYPES.items():
        for r in read_jsonl(args.jbz_orig / "annotated" / fn):
            refs.append((t, words(r["text"])))

    typed = []
    weak = 0
    tags = Counter()
    for i, r in enumerate(gold):
        w = words(r["text"])
        best, best_t = 0.0, None
        for t, ref in refs:
            q = len(w & ref) / max(1, len(w | ref))  # Jaccard overlap of the opening words
            if q > best:
                best, best_t = q, t
        weak += best < 0.8
        typed.append((f"jbz-{i}", best_t, r["text"]))
        for lbl in r.get("label", []):
            tags[lbl[2]] += 1
    print("Reports per type:", dict(Counter(t for _, t, _ in typed)),
          f"(reports whose type match has word overlap below 0.8: {weak})")

    rng = random.Random(args.seed)
    sample = []
    for t in TYPES:
        pool = [x for x in typed if x[1] == t]
        sample += rng.sample(pool, min(args.n_per_type, len(pool)))
    rng.shuffle(sample)  # mixed order, so the type does not prime the annotator

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "doccano_import.jsonl", "w", encoding="utf-8") as f:
        for uid, t, text in sample:
            f.write(json.dumps({"text": text, "label": [], "jbz_uid": uid, "report_type": t}, ensure_ascii=False) + "\n")
    labels = [{"text": tag, "background_color": "#%06x" % (0x5A9BD5 + 0x13579 * k & 0xFFFFFF),
               "text_color": "#ffffff"} for k, tag in enumerate(sorted(set(CATEGORIES) | set(tags)))]
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({
        "gold_file": str(args.gold), "seed": args.seed, "n_per_type": args.n_per_type,
        "sample": [{"uid": u, "report_type": t} for u, t, _ in sample]}, indent=2), encoding="utf-8")

    print(f"Sampled {len(sample)} reports:", dict(Counter(t for _, t, _ in sample)))
    print(f"Doccano files (contain text): {out}")
    print(f"Manifest (uids only):         {args.manifest}")
    print(f"Label set: {len(set(CATEGORIES) | set(tags))} categories (guideline set plus subtypes found in the gold)")


if __name__ == "__main__":
    main()
