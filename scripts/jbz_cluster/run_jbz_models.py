"""
Run every CMPB revision model on the external JBZ test set inside the training image
(lmmasters/ghmschrft-train:latest), with the released pipeline code (process.py).

Called by jbz_eval.sh. Mounts:
  /runs     the revision run folders (read-only)
  /code     process.py and nlp-task-configuration.json from the GHMSCHRFT repo, and this file
  /input    docker_input.jsonl (the 340 JBZ reports)
  /output   one folder per run with reports_orig_with_phi_predictions.jsonl
  /workdir  scratch for dragon_baseline

Detection, merging and RAPPORT_ID refinement are exactly process.py's. Only two
things differ from the released pipeline: the model folder is passed in rather
than read from /opt/app/model, and the surrogate step and the two anonymized-text
outputs are skipped, because only the predictions are scored.
Prints run names and counts only, never report text.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/code")
import process as P  # noqa: E402
from dragon_baseline import DragonBaseline  # noqa: E402
from dragon_baseline.nlp_algorithm import TaskDetails  # noqa: E402

RUNS, OUT, INP = Path("/runs"), Path("/output"), Path("/input/docker_input.jsonl")
NAME = re.compile(r"^(full|no_hips|no_synthetic)_s\d+")

P.apply_hips_to_anonymized_text = lambda text, seed: ""


class Runner(P.ReportAnonymizer):
    def __init__(self, model_dir, **kwargs):
        DragonBaseline.__init__(self, **kwargs)
        self.df = None
        self.results = None
        self.model_save_dir = str(model_dir)
        self.task = TaskDetails.from_json(Path("/code/nlp-task-configuration.json"))
        self.common_prefix = []

    def save(self, results=None, output_dir=None):
        results = results if results is not None else self.results
        output_dir = Path(output_dir if output_dir is not None else self._output_path)
        pd.DataFrame([{"uid": c.uid, "text": c.text_annot, "label": c.phi_predictions} for c in results]).to_json(
            output_dir / "reports_orig_with_phi_predictions.jsonl", lines=True, orient="records")


def final_model(run):
    return [p.parent for p in run.rglob("model.safetensors")
            if not re.fullmatch(r"checkpoint-\d+", p.parent.name) and (p.parent / "tokenizer.json").exists()]


def main():
    runs = sorted(d for d in RUNS.iterdir() if d.is_dir() and NAME.match(d.name))
    print(f"{len(runs)} runs", flush=True)
    for run in runs:
        out = OUT / run.name
        if (out / "reports_orig_with_phi_predictions.jsonl").exists():
            print(f"[{run.name}] already done", flush=True)
            continue
        cands = final_model(run)
        if len(cands) != 1:
            print(f"[{run.name}] expected one final model folder, found {len(cands)}: "
                  f"{[str(c.relative_to(run)) for c in cands]}; skipped", flush=True)
            continue
        print(f"[{run.name}] model {cands[0].relative_to(run)}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        Runner(model_dir=cands[0], input_path=INP, output_path=out).process()
        print(f"[{run.name}] done", flush=True)


if __name__ == "__main__":
    main()
