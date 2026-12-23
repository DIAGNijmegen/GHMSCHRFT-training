"""
Run DEDUCE 3.0.6 with locally extended lookup lists (reviewers 1.7, 2.5, 3.17).

Variants:
  default          DEDUCE as released (to check that the existing predictions reproduce)
  names            + the Dutch first-name and surname lists of the old Radboudumc
                   report anonymizer (names_lookup_lists.json)
  names_hospitals  + its Dutch hospital list (dutch_hospitals.csv, names and
                   abbreviations) and observed hospital names

The lists are added to a copy of DEDUCE's own lookup folder, so DEDUCE's own
cleaning and whitelist filtering apply. Runs on the original report text and
converts character spans to the test-set tokens like run_deduce.py.

Usage (from the training repo root):
    python evaluation/baselines/deduce/run_deduce_extended.py --variant names `
        --input <readerstudy output>/docker_input.jsonl `
        --anonymizer-config <diag-radiology-report-anonymizer>/src/report_anonymizer/config
"""
import argparse, csv, json, shutil, sys, time
from pathlib import Path

import deduce as deduce_lib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _utils import align_tokens_to_text, char_spans_to_bio

CASES = Path("predictions/cases_GHMSCHRFT-v1.json")
HERE = Path(__file__).resolve().parent


def append(path: Path, items):
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    seen = set(old)
    new = [x for x in (i.strip() for i in items) if len(x) >= 2 and x not in seen and not seen.add(x)]
    path.write_text("\n".join(old + new) + "\n", encoding="utf-8")
    return len(new)


def build_lookup(variant, cfg: Path, work: Path) -> Path:
    src = Path(deduce_lib.__file__).parent / "data" / "lookup"
    dst = work / f"lookup_{variant}"
    if (dst / "done").exists():
        return dst
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("cache", "*.pickle"))
    names = json.load(open(cfg / "names_lookup_lists.json", encoding="utf-8"))["person_names"]
    n1 = append(dst / "src/names/lst_first_name/items.txt", names["first_names"])
    n2 = append(dst / "src/names/lst_surname/items.txt", names["family_names"])
    print(f"added {n1} first names and {n2} surnames")
    if variant == "names_hospitals":
        rows = list(csv.DictReader(open(cfg / "dutch_hospitals.csv", encoding="utf-8")))
        obs = json.load(open(cfg / "observed_hospital_names.json", encoding="utf-8"))
        h1 = append(dst / "src/institutions/lst_hospital/items.txt", [r["Ziekenhuis"] for r in rows] + obs)
        h2 = append(dst / "src/institutions/lst_hospital_abbr/items.txt", [r["Afkorting"] for r in rows if r["Afkorting"]])
        print(f"added {h1} hospital names and {h2} abbreviations")
    (dst / "done").write_text("")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["default", "names", "names_hospitals"], required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--anonymizer-config", type=Path)
    ap.add_argument("--work-dir", type=Path, default=HERE, help="where the extended lookup folder is built")
    a = ap.parse_args()
    if a.variant == "default":
        d = deduce_lib.Deduce()
    else:
        lk = build_lookup(a.variant, a.anonymizer_config, a.work_dir)
        t = time.time()
        d = deduce_lib.Deduce(lookup_data_path=lk, cache_path=lk)
        print(f"lookup structures built in {time.time() - t:.0f} s")
    txt = {json.loads(l)["uid"]: json.loads(l)["text"] for l in open(a.input, encoding="utf-8") if l.strip()}
    cs = json.load(open(CASES, encoding="utf-8"))
    out, t = [], time.time()
    for sub in ("main", "jbz"):
        for c in cs[sub]:
            text = txt[c["uid"]]; pos = align_tokens_to_text(c["text_parts"], text)
            if pos is None: text = " ".join(c["text_parts"])
            doc = d.deidentify(text)
            spans = [[x.start_char, x.end_char, x.tag] for x in doc.annotations]
            out.append({"uid": c["uid"], "deduce_labels": char_spans_to_bio(c["text_parts"], spans, pos)})
    print(f"{len(out)} reports in {time.time() - t:.0f} s")
    path = HERE / f"predictions_{a.variant}.json"
    json.dump(out, open(path, "w", encoding="utf-8"))
    print(f"written {path}")


if __name__ == "__main__":
    main()
