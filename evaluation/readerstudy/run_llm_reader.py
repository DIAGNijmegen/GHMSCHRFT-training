"""
Run an LLM as an additional "reader" in the end-to-end residual-risk reader
study, for direct comparison against the five human readers (Table 3).

This is an EXPLORATORY addition on top of the original reader-study protocol
-- it is a new inference run, not a re-analysis of saved outputs, so it sits
outside the "no new experiments" constraint the rest of this revision has
followed. Discussed with Luc 2026-09-14 as a quick experiment; treat any
numbers it produces as a pilot check, not manuscript-ready evidence, until
reviewed.

It reads exactly the file the human readers saw (doccano_for_readers.jsonl)
and asks a local Ollama model to play the same role they did: read a
HIPS-anonymized report and flag any fragment that looks like real, leaked PHI
rather than a fake surrogate, using the same two-label scheme readers used in
Doccano (ZEKER_FOUT = certain, MOGELIJK_FOUT = suspected). Output is written
in exactly the schema evaluate_readers.py expects, so it can be scored
identically to a human reader annotation file -- no changes to the scoring
code are needed.

No report text leaves the local network: this script only ever talks to the
--host you give it (default: the self-hosted qwen3:30b instance on the DIAG
network), the same way qwen3 was already used locally for synthetic-report
generation. Do not point --host at a third-party/cloud endpoint.

Usage:
    # 1. Make sure the reader-study files exist first (see STATUS.md --
    #    they were not present in this checkout as of 2026-09-14):
    #      evaluation/readerstudy/output/doccano_for_readers.jsonl
    #      evaluation/readerstudy/output/reader_cases.jsonl
    #      evaluation/readerstudy/output/errors_only_annotations.jsonl

    # 2. Smoke-test on a couple of cases first:
    python evaluation/readerstudy/run_llm_reader.py --host http://10.21.4.208:11434 \
        --model qwen3:30b --limit 3

    # 3. Full run (resumable -- safe to re-run after a crash or interrupt):
    python evaluation/readerstudy/run_llm_reader.py --host http://10.21.4.208:11434 \
        --model qwen3:30b --resume

    # 4. Score it exactly like a human reader:
    python evaluation/readerstudy/evaluate_readers.py \
        --annotations evaluation/readerstudy/output/reader_annotations/llm_qwen3-30b.jsonl \
        --no-spans

Known Ollama/Qwen3 gotcha: combining "think" mode with "format": "json" has
been reported to sometimes produce empty or invalid JSON for Qwen3 models
(ollama/ollama issues #10929, #10976). This script defaults to leaving think
at the model's own default; if you see a lot of "could not parse model
output" lines, retry with --think false.

Observed failure mode (2026-09-14): with think left at the model default,
`response` came back completely empty (0 chars) for every case -- the model's
entire output went into the `thinking` channel and nothing was ever emitted
as the final answer, most likely because it never finished "thinking" within
the available context/token budget. Two mitigations are now built in: (1) if
`response` fails to parse, the script now also tries parsing `thinking` as a
fallback, since Qwen3/Ollama combinations sometimes leak the final JSON there
instead of `response` (fallback use is recorded in the output as
`_fallback_source: "thinking"`); (2) `--num-ctx` lets you raise the context
window if truncation (not the think/json bug) turns out to be the cause. Try
--think false first -- it is still the most likely fix and avoids burning
context on hidden reasoning at all.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUTPUT_DIR = Path("evaluation/readerstudy/output")
VALID_LABELS = {"ZEKER_FOUT", "MOGELIJK_FOUT"}

PROMPT_TEMPLATE = """You are reviewing a Dutch clinical report that has already been passed through an automated de-identification pipeline. Every piece of personally identifying information (PHI) the pipeline detected has been replaced with realistic but FAKE substitute information (fake names, fake dates, fake hospitals, fake numbers, etc.), so the text still reads naturally. The pipeline is not perfect: occasionally a fragment of REAL, ORIGINAL identifying information survives unchanged in the text below, mixed in among the fake replacements.

Read the report and decide, for each fragment that looks like it might be genuine original identifying information (as opposed to a plausible fake substitute), whether you are:
  - certain it is real leaked PHI -> label "ZEKER_FOUT"
  - unsure, but suspicious it might be -> label "MOGELIJK_FOUT"

You cannot check any external record. Judge only from internal cues: a fragment that looks out of place, inconsistent with the surrounding (fake) details, unusually specific, or simply not the kind of thing a random-generator would produce.

Respond with ONLY a JSON object of exactly this form, and nothing else -- no explanation, no markdown fences:
{{"findings": [{{"text": "<fragment copied VERBATIM from the report>", "label": "ZEKER_FOUT"}}]}}

If you find nothing suspicious, respond with exactly {{"findings": []}}.

Report:
\"\"\"
{text}
\"\"\"
"""


def ollama_generate(host: str, model: str, prompt: str, seed: int, temperature: float,
                     think, timeout: float, num_ctx=None) -> dict:
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"seed": seed, "temperature": temperature},
    }
    if think is not None:
        payload["think"] = think
    if num_ctx is not None:
        payload["options"]["num_ctx"] = num_ctx
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def strip_think(text: str) -> str:
    """Some Qwen3 builds leak <think>...</think> into `response` even with format=json."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_findings(raw: str):
    """Return list of (fragment_text, label) or None if unparseable."""
    raw = strip_think(raw)
    obj = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
    if obj is None or "findings" not in obj:
        return None

    out = []
    for f in obj.get("findings", []):
        if not isinstance(f, dict):
            continue
        text = (f.get("text") or "").strip()
        label = f.get("label")
        if not text or label not in VALID_LABELS:
            continue
        out.append((text, label))
    return out


def find_all_occurrences(fragment: str, text: str):
    """All non-overlapping occurrences of fragment in text. We don't know which
    occurrence the model meant, so (conservatively) every occurrence is flagged;
    this can only help recall against the gold span, never hurt it, at the cost
    of possibly counting extra false positives if the fragment is common."""
    spans = []
    start = 0
    while True:
        idx = text.find(fragment, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(fragment)))
        start = idx + 1
    return spans


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="http://10.21.4.208:11434",
                     help="Ollama base URL (self-hosted only -- see module docstring)")
    ap.add_argument("--model", default="qwen3:30b")
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out-name", default=None,
                     help="Reader annotation filename stem (default: derived from --model)")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N cases")
    ap.add_argument("--case-index", type=int, nargs="+", default=None,
                     help="Only process specific case_index values")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--think", choices=["true", "false"], default=None,
                     help="Force Ollama 'think' mode on/off; omit to use the model default")
    ap.add_argument("--num-ctx", type=int, default=None,
                     help="Override Ollama's context window (options.num_ctx). Try raising this "
                          "if --think false alone doesn't fix empty/unparseable responses -- the "
                          "report + prompt + hidden reasoning may be exceeding the model's default.")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between requests")
    ap.add_argument("--resume", action="store_true",
                     help="Skip case_index values already present in the output file")
    ap.add_argument("--dry-run", action="store_true",
                     help="Print the exact prompt for the first selected case and exit; no network call")
    args = ap.parse_args()

    doccano_file = args.output_dir / "doccano_for_readers.jsonl"
    if not doccano_file.exists():
        print(f"Not found: {doccano_file}")
        print("The reader-study input files are not in this checkout (see STATUS.md).")
        print("Run prepare_readerstudy.py --finalize first, or point --output-dir at the")
        print("location that actually holds doccano_for_readers.jsonl / reader_cases.jsonl /")
        print("errors_only_annotations.jsonl.")
        sys.exit(1)

    cases = load_jsonl(doccano_file)
    if args.case_index:
        wanted = set(args.case_index)
        cases = [c for c in cases if c["case_index"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("No cases selected (check --case-index / --limit).")
        sys.exit(1)

    if args.dry_run:
        print(PROMPT_TEMPLATE.format(text=cases[0]["text"]))
        return

    model_stem = args.out_name or ("llm_" + re.sub(r"[^A-Za-z0-9]+", "-", args.model).strip("-"))
    out_dir = args.output_dir / "reader_annotations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_stem}.jsonl"

    results = {}
    retry_indices = set()
    if args.resume and out_path.exists():
        for r in load_jsonl(out_path):
            results[r["case_index"]] = r  # keep it in the file even if it gets retried below
            if r.get("_error"):
                retry_indices.add(r["case_index"])
        n_done = len(results) - len(retry_indices)
        print(f"Resuming: {n_done} case(s) already done in {out_path}"
              + (f", {len(retry_indices)} previously-errored case(s) will be retried "
                 "if selected by --limit/--case-index" if retry_indices else ""))

    think_flag = {"true": True, "false": False}.get(args.think)

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            for c_idx in sorted(results, key=lambda k: int(k)):
                f.write(json.dumps(results[c_idx], ensure_ascii=False) + "\n")

    n_err = 0
    for i, case in enumerate(cases, start=1):
        idx = case["case_index"]
        if idx in results and idx not in retry_indices:
            continue
        text = case["text"]
        prompt = PROMPT_TEMPLATE.format(text=text)
        t0 = time.monotonic()
        try:
            body = ollama_generate(args.host, args.model, prompt, args.seed,
                                    args.temperature, think_flag, args.timeout,
                                    num_ctx=args.num_ctx)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"[{i}/{len(cases)}] case {idx}: request failed ({e}); recorded as no findings")
            results[idx] = {"case_index": idx, "label": [], "_error": str(e)}
            n_err += 1
            save()
            continue

        elapsed = time.monotonic() - t0
        eval_count = body.get("eval_count")
        prompt_eval_count = body.get("prompt_eval_count")
        timing_note = f" [{elapsed:.1f}s, prompt_tokens={prompt_eval_count}, output_tokens={eval_count}]"
        raw = body.get("response", "")
        thinking_raw = body.get("thinking", "") or ""
        findings = parse_findings(raw)
        fallback_used = False
        if findings is None and thinking_raw:
            findings = parse_findings(thinking_raw)
            fallback_used = findings is not None
        if findings is None:
            print(f"[{i}/{len(cases)}] case {idx}: could not parse model output "
                  f"(response {len(raw)} chars, thinking {len(thinking_raw)} chars); "
                  f"recorded as no findings{timing_note}")
            results[idx] = {
                "case_index": idx, "label": [],
                "_error": "unparseable_response", "_raw": raw[:500],
                "_thinking_preview": thinking_raw[:300],
            }
            n_err += 1
        else:
            spans = []
            for frag, label in findings:
                for s, e in find_all_occurrences(frag, text):
                    spans.append([s, e, label])
            results[idx] = {"case_index": idx, "label": spans}
            if fallback_used:
                results[idx]["_fallback_source"] = "thinking"
            src_note = " (parsed from `thinking`, not `response`)" if fallback_used else ""
            print(f"[{i}/{len(cases)}] case {idx}: {len(findings)} finding(s) -> "
                  f"{len(spans)} located span(s){src_note}{timing_note}")

        # Always record timing/token diagnostics, success or failure, so runs
        # with different --think settings can be compared after the fact
        # without relying on console scrollback.
        results[idx]["_elapsed_s"] = round(elapsed, 2)
        results[idx]["_prompt_tokens"] = prompt_eval_count
        results[idx]["_output_tokens"] = eval_count
        results[idx]["_thinking_len"] = len(thinking_raw)

        save()
        if args.sleep:
            time.sleep(args.sleep)

    print(f"\nDone. {len(results)} case(s) written -> {out_path}")
    if n_err:
        print(f"{n_err} case(s) had request/parse errors and were recorded as no findings "
              "-- review before trusting the numbers (try --think false if most failures "
              "are unparseable-output errors).")
    print("\nScore with:")
    print(f"  python evaluation/readerstudy/evaluate_readers.py "
          f"--annotations {out_path} --no-spans")


if __name__ == "__main__":
    main()
