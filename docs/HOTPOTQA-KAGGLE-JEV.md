# Jev on the saved Kaggle Qwen 9B / Nemotron answers

Collection explicitly authorized on 2026-12-03 after both generation versions
finished successfully. The collection contacted Jev only. On the same date the
user separately authorized offline readout fitting, paired comparison, documentation,
commit and push. Gemma Kaggle sessions and existing judge scores remain intact.

## Inputs and checks

- Qwen: `odinodinodin/hotpotqa-qwen9b-20261203t061141z/1`.
- Nemotron: `odinodinodin/hotpotqa-nemotron4b-20261203t061141z/1`.
- Downloaded immutable final ZIPs and their external SHA-256 manifests are under
  ignored `kaggle/hotpotqa_pair/out/jev-import-<name>-v1/`. Saved Kaggle copies
  remain intact. No regeneration or array rewriting is performed.
- `pipeline/jev_hotpot_kaggle.py` verifies every archived file, the inner/outer
  manifests, the actual pre-generation submission config, the canonical source
  layer/probe fingerprint, all 200+500 IDs, official EM/F1 labels, full A/C arrays,
  BOS/prompt lengths, state positions, runtime flags, and passed gates/verify.
- Each checker receives the same eligible question IDs from the original Qwen
  0.8B fixed **199-question test**, never train IDs. The full original paragraphs
  are used in their original order. Incomplete candidates are excluded without
  replacement. Both downloaded runs have all 199 test candidates eligible.

## Unchanged judge recipe and exact cache

Same endpoint, `jev-1.13-free`, three checks and acceptance score as
`pipeline/jev_hotpot_pilot.py`. No gold answer, label, source model name or probe
score goes to the API. `candidate_answers.json` and `protocol.json` are saved
before requesting new judgments.

The existing archive cache is used only for a matching **question ID and SHA-256
of the full request body** under the same endpoint/model/questions. Completed
judgments from this pair can also supply exact matches for the second model.
`reused_from` records the exact source file and its SHA-256. Only one sequential
worker calls the gateway; every response is flushed to disk immediately.

At initial preparation, 182/199 Qwen requests and 168/199 Nemotron requests
matched the old cache: at most 48 new calls for 398 judgments. Cross-matches from
newly completed Qwen judgments may reduce this further. One uncached Qwen
request succeeded in the smoke test, then both full collections were started.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
# Validate/replay without contacting the API:
.\pipeline\.venv\Scripts\python.exe pipeline\jev_hotpot_kaggle.py qwen9b nemotron4b --mode offline
# Resume only missing judgments with the same .env configuration:
.\pipeline\.venv\Scripts\python.exe -u pipeline\jev_hotpot_kaggle.py qwen9b nemotron4b --mode run
```

Do not run a second worker while the first is active. This client runs on the
local PC; if it is shut down, saved judgments remain and the same command resumes
them. This differs from autonomous generation on Kaggle.

Collection completed: **199/199 per generator**, 42 new successful requests,
356 exact-cache results, 81,076 new input tokens. Qwen: 17 new / 182 cached;
Nemotron: 25 new / 174 cached (including six matches from the completed Qwen set).
The 120-second shell timeout interrupted an earlier worker; resume retained the
saved responses. The final sequential worker completed successfully.

Outputs: `pipeline/out/jev_hotpot_kaggle_v1/{qwen9b,nemotron4b}/` with the frozen
request protocol, candidate answers, raw/cache judgments and completed Jev-only
metrics in `result.json`. These immutable reports remain Jev-only. The paired
readout comparison below uses new directories and does not overwrite them.

## Offline readout and paired comparison, 2026-12-03

`pipeline/hotpotqa_kaggle_readout.py` revalidates the saved ZIPs and completed judge
protocols, imports run artifacts byte-for-byte using exclusive creation, and checks
the split against the pre-generation archived series protocol and original 0.8B
reference. Identical existing import files may be read; different ones are rejected.
No model generation or API call occurs. A completed readout directory cannot be reused.

Same fixed 300/199 ID split, inner 240/60 split, target-train scaling, scratch
Newton/IRLS, validation AUROC and lambda grid **30/300/1000** as the local series.
Scaling uses all eligible target train rows, including inner validation, exactly
as the existing implementation; test rows never affect scaling or fitting. Feature
C/16 for Qwen and C/20 for Nemotron was selected by the original TriviaQA probe.
Frozen source weights/standardization remain unchanged. Truncated or otherwise
ineligible responses are excluded without replacing IDs. The adapted probe uses
target labels; the frozen probe and zero-shot Jev do not.

| Generator | Eligible main / train / test | Lambda | Test EM correct | Adapted errors/100; AUROC | Frozen errors/100; AUROC | Jev errors/100; AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 498 / 298 / 199 | 30 | 129 | 23; 0.6592 | 30; 0.6068 | 28; 0.5895 |
| Nemotron 3 Nano 4B | 499 / 299 / 199 | 1000 | 122 | 27; 0.6462 | 37; 0.5630 | 33; 0.5664 |

Qwen validation AUROC ties at 30/300 (0.6464); first-in-grid tie rule chooses 30.
Nemotron validation AUROC is highest at 1000 (0.7227). Test data did not choose lambda.

| Generator | Risk Jev minus adapted, pp [95% CI] | AUROC adapted minus Jev [95% CI] | First-token logprob errors/100 | Negative entropy errors/100 |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | +5 [−4, +15] | +0.0698 [−0.0497, +0.1891] | 27 | 27 |
| Nemotron 3 Nano 4B | +6 [−3, +15] | +0.0798 [−0.0327, +0.1926] | 28 | 26 |

Paired question bootstrap: 1000 draws, seed 42, percentile intervals, conditional
on the fitted model; no multiplicity correction. Both risk and AUROC intervals
include zero. Point estimates favor adaptation over Jev, but superiority or
noninferiority is not established. Nemotron entropy is slightly better than the
adapted probe (AUROC 0.6601 vs 0.6462). No universal advantage over first-token
signals is established. All methods use the same candidate answers, 199 IDs,
official `hotpot_em`, top 100 and original-row tie rule. The questions are shared
across generators; do not treat the resulting model/question pairs as independent.

Outputs:

- `pipeline/out/{pilot,main}_<model>_hotpotqa_kaggle_20261203t061141z/`: exact archived
  configs, A/C arrays, labels, meta, gates and full verification. No target fit is
  stored inside these immutable run folders.
- `pipeline/out/kaggle_hotpotqa_provenance_v1/<model>/`: saved execution configuration,
  original split and series protocol, manifests, summaries and authorization.
- `pipeline/out/hotpotqa_kaggle_readouts_v1/<model>/`: protocol, adapted weights,
  all 199 test scores, frozen/adapted metrics and fit provenance.
- `pipeline/out/jev_hotpot_kaggle_comparison_v1/<model>/`: separate protocol,
  paired scores for five methods, metrics and paired bootstrap intervals.

Both pilots and mains are registered by provenance entries in `scripts/build_runs.py`.
`RUNS.json` is generated from artifacts. `probe_status=separate_frozen_and_adapted_readout`
distinguishes these analyses from the frozen TriviaQA protocol and old transfer format.
Pinned submission plans/results, actual submitted scripts and kernel metadata
are versioned in `kaggle/hotpotqa_pair/submissions/`;
the ignored build payload is not required to revalidate the plan on a fresh clone.
Heavy `.npy` files and logs stay out of git; saved private Kaggle `/1` outputs and
their checksummed ZIPs remain the recovery source.

Validation: 137 unit tests passed; registry reproducibility and state checks passed;
doctor reported zero failures/warnings. A separate repeated fit reproduced `w`,
`mu` and `sd` exactly for both generators; `determinism_validation.json` records
this without overwriting the fitted model or scores. Primary judge reports and
source weights retained their original hashes.

```powershell
# New create-only fit, only when outputs do not already exist and ZIPs are restored:
.\pipeline\.venv\Scripts\python.exe pipeline\hotpotqa_kaggle_readout.py qwen9b nemotron4b
# Reproduce committed comparisons without API credentials or hidden arrays:
.\pipeline\.venv\Scripts\python.exe -m unittest discover -s pipeline\tests -p test_hotpotqa_kaggle_readout.py -v
```
