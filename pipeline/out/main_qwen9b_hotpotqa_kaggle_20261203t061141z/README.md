# Qwen3.5-9B: saved Kaggle HotpotQA main

Source: private saved version `odinodinodin/hotpotqa-qwen9b-20261203t061141z/1`.
Imported byte-for-byte from its verified final ZIP; no regeneration or resume.
500 rows, 311 official EM-correct, C/16, arrays `[500,1,4096]`, full verify 0/0.
Wall time for main: 1572.2 seconds. Two truncated train candidates are excluded
from the downstream readout; all 199 fixed test candidates remain eligible.

The original metadata labels all 500 rows `test` for dataset evaluation. Readout
train/test assignments are defined separately by the pre-generation fixed split.
No fitting outputs or synthetic runner record were added to this directory.

- Provenance: `../kaggle_hotpotqa_provenance_v1/qwen9b/`.
- Adapted/frozen readout: `../hotpotqa_kaggle_readouts_v1/qwen9b/`.
- Paired Jev comparison: `../jev_hotpot_kaggle_comparison_v1/qwen9b/`.
- Protocol: `../../../docs/HOTPOTQA-KAGGLE-JEV.md`.

Heavy arrays stay on disk and in the saved Kaggle outputs, outside git.
