# HotpotQA: autonomous pairs on Kaggle

## Second pair: Gemma 4 12B and 26B-A4B

Explicitly authorized on 2026-12-03 after the first pair completed. Same autonomous
200-pilot → full checks/budget → 500-main workflow, all original HotpotQA contexts,
no Jev. Saved private kernel versions:

| Model | Kernel | Version | First confirmed state |
|---|---|---:|---|
| Gemma 4 12B Q4_K_M, C/28, D=3840 | `odinodinodin/hotpotqa-gemma12b-20261203t121026z` | 1 | `QUEUED` |
| Gemma 4 26B-A4B UD-Q4_K_M, C/16, D=2816 | `odinodinodin/hotpotqa-gemma26b-20261203t121026z` | 1 | `QUEUED` |

Input dataset: `odinodinodin/hs-hotpot-pair-20261203t121026z`, private and isolated.
GPU quota checked before submission: **28.16 h remaining**, 1.84 h used. Same
2-hour main estimate limit, 1-hour pilot / 2-hour main child timeouts and 4-hour
kernel timeout. Both request T4 x2, `-ngl 99 -sm layer -ts 1,1`. The conservative
maximum 16 GPU-hour envelope for two 4-hour, two-T4 sessions fits that quota.

Gemma 26B uses the exact canonical HF revision/size/hash already pinned in
`kaggle/gemma4_26b_a4b/make_nb.py`. The historical 12B run did not retain a local
GGUF or pin its hash. Its target uses the same repository and filename, pinned
to revision `fc034cfff751157913579611efad8462ac1be606` (2026-07-17, before the
source run), with HF LFS SHA-256 checked before submission and file SHA-256
checked again after download. This is not a direct byte comparison with the old
12B source model. Source 12B llama.cpp also differs; the new run uses build
12033/`785322d17`, like the rest of the new HotpotQA series.

Download later without restarting the jobs:

```powershell
$PY = '.\pipeline\.venv\Scripts\python.exe'
& $PY kaggle\hotpotqa_pair\remote.py kernels status odinodinodin/hotpotqa-gemma12b-20261203t121026z/1
& $PY kaggle\hotpotqa_pair\remote.py kernels status odinodinodin/hotpotqa-gemma26b-20261203t121026z/1
& $PY kaggle\hotpotqa_pair\remote.py kernels output odinodinodin/hotpotqa-gemma12b-20261203t121026z/1 -p kaggle\hotpotqa_pair\out\gemma12b-v1
& $PY kaggle\hotpotqa_pair\remote.py kernels output odinodinodin/hotpotqa-gemma26b-20261203t121026z/1 -p kaggle\hotpotqa_pair\out\gemma26b-v1
```

Results are archived under `/kaggle/working` and saved with their kernel version,
as described below. `QUEUED` only confirms acceptance; neither pilot success nor
GPU allocation was claimed at that point.

## First pair: Qwen3.5-9B and Nemotron 3 Nano 4B

User-authorized on 2026-12-03: two parallel GPU runs; each runs a 200-row pilot,
checks it, estimates the cost, and conditionally runs the same 500 main questions
as the earlier local series. **No Jev requests.** No local process is required
for the pilot-to-main transition.

## Submitted versions

| Model | Saved Kaggle kernel | Version |
|---|---|---:|
| Qwen3.5-9B Q4_K_M | `odinodinodin/hotpotqa-qwen9b-20261203t061141z` | 1 |
| NVIDIA-Nemotron-3-Nano-4B Q4_K_M | `odinodinodin/hotpotqa-nemotron4b-20261203t061141z` | 1 |

Both were confirmed `KernelWorkerStatus.RUNNING` after submission. This is a
submission record, not a claim that a pilot/main run has passed. Inspect
`SUCCESS.json` or `FAILURE.json` in the saved outputs after completion.

**Completion confirmed later on 2026-12-03:** both versions are `COMPLETE` and
their downloaded `SUCCESS.json` reports show 500 main rows, passed gates and
zero verification failures. Qwen: 311/500 EM, 1572.2 s main wall time; Nemotron:
305/500 EM, 902.8 s. These are generator EM counts, not probe quality measurements.
Small summary/manifests were downloaded into ignored `out/completed-*-v1/`;
hidden arrays remain in the saved Kaggle outputs and have now also been imported
byte-for-byte into local `pipeline/out/{pilot,main}_<model>_hotpotqa_kaggle_20261203t061141z/`.
The offline probe/Jev comparison is complete: Qwen adapted 23/100 errors vs Jev
28/100; Nemotron 27/100 vs 33/100. Both paired 95% intervals include zero.
Frozen controls and first-token baselines are included in the
[analysis protocol](../../docs/HOTPOTQA-KAGGLE-JEV.md); weights/scores live in
`pipeline/out/hotpotqa_kaggle_readouts_v1/`, paired reports in
`pipeline/out/jev_hotpot_kaggle_comparison_v1/`. Existing Jev-only reports are retained.

At the documentation check on 2026-12-03 both Gemma versions still report `QUEUED`;
their pilot/main success is not claimed and they are not included in the comparison.

The isolated **private** input dataset is
`odinodinodin/hs-hotpot-pair-20261203t061141z`. The shared older `hs-src` dataset
and historical notebooks were not modified. Original requested IDs started with
`hs-hotpot-`; on initial creation Kaggle normalized them from their titles to
the `hotpotqa-` IDs above. Use the confirmed IDs in this document.

## Protocol and budget

- Inputs are byte-identical to `pipeline/data/hotpotqa_qwen08_v2/`: 200 pilot and
  500 main IDs, all supplied paragraphs. The existing 300/199 train/test IDs are
  copied as provenance; there is no fitting or test-driven layer selection here.
- Qwen C/16, D=4096; Nemotron C/20, D=3136. Save A and C of that single
  source-selected model layer, float16 `[N,1,D]`, as in the local HotpotQA series.
- Exact local model SHA-256 values match the pinned Hugging Face downloads.
  llama.cpp `785322d17f2d51e5185cf996a1f4e46d87640841`, build 12033;
  model-specific stock template and tokenizer BOS policy; max_len=8192,
  max_new_tokens=64, raw argmax. No `-b/-ub` flags or inference core changes.
- Each kernel requests T4 x2, layer split 1:1, `-ngl 99`. Runtime/source/model
  hashes, GPU info, rendered-prompt token diagnostics and execution flags are saved.
- Pilot checks input/ID alignment, BOS and answer space, structure, official EM
  labels/class balance, repetition/protocol leak, selected layer, array shape,
  finite/nonzero vectors, and `verify_run.py --full` before main. Nemotron source
  TriviaQA readout used historical no-BOS; this target uses correct BOS.
- Quota before submission: 0 used, **30 GPU-hours remaining**, refresh
  `2026-12-05T00:00:00+00:00`. Main must project <=2 h using conservative pilot
  wall time, including model load; pilot child timeout 1 h, main timeout 2 h,
  committed-kernel timeout 4 h. Even if two T4s are billed separately,
  the maximum requested session envelope for both kernels is 16 GPU-hours.
  This is an upper bound, not a measured consumption.

## Surviving a local PC shutdown

These are **committed batch kernel versions**, submitted through `kernels push`,
not an unsaved interactive session. Artifacts are written under
`/kaggle/working`; model weights, compilation and download caches stay in `/tmp`.
At normal completion Kaggle saves working-directory outputs with that version,
which can be retrieved later even after the runtime is gone. The old saved
Gemma 26B-A4B outputs from 2026-11-04 were still listed by the API on 2026-12-03.
The `SUCCESS.txt` file from that exact old version `/2` was also downloaded again
on 2026-12-03 and read successfully, independently of the historical local copy.

The script creates `hotpotqa-<tag>-pilot.zip` and `hotpotqa-<tag>-final.zip`, plus
per-file SHA-256 manifests. Ordinary Python/child-process failures are caught,
recorded in `FAILURE.json`, and the script finishes normally to let Kaggle save
the diagnostic files. A bounded main run leaves time for archiving. This is not
a guarantee against a Kaggle outage or abrupt platform termination before saving;
the in-session pilot archive becomes persistent only when the version's outputs
have been saved. Do not delete or overwrite either saved version.

After restarting this PC, no resubmission is needed:

```powershell
$PY = '.\pipeline\.venv\Scripts\python.exe'
& $PY kaggle\hotpotqa_pair\remote.py kernels status odinodinodin/hotpotqa-qwen9b-20261203t061141z/1
& $PY kaggle\hotpotqa_pair\remote.py kernels status odinodinodin/hotpotqa-nemotron4b-20261203t061141z/1
& $PY kaggle\hotpotqa_pair\remote.py kernels output odinodinodin/hotpotqa-qwen9b-20261203t061141z/1 -p kaggle\hotpotqa_pair\out\qwen9b-v1
& $PY kaggle\hotpotqa_pair\remote.py kernels output odinodinodin/hotpotqa-nemotron4b-20261203t061141z/1 -p kaggle\hotpotqa_pair\out\nemotron4b-v1
```

`remote.py` reads `KAGGLE_API_TOKEN` from ignored `.env` without printing it. The
token is never uploaded into the private dataset, kernel source or output.
Download directories are ignored. Check manifests, `SUCCESS.json`, 500 meta rows,
`verify.json`, and both hidden-array shapes before importing into `pipeline/out`.
Do not overwrite existing local runs or regenerate just because download was delayed.

For a future explicitly authorized new run, `prepare.py` creates new timestamped
payloads under `_build/`; it does not submit anything. Installed CLI for this
submission: Kaggle 2.2.5 in `pipeline/.venv`.

Example preparation (quota argument must come from a fresh authenticated check):
`python kaggle/hotpotqa_pair/prepare.py gemma12b gemma26b --quota-hours 28.16`.
Exactly two distinct supported models and at least 16 remaining GPU-hours are
required. Do not rerun preparation/submission merely to fetch finished results.
