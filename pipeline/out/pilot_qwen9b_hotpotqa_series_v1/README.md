# Qwen3.5-9B Q4_K_M · HotpotQA: остановка до первого вопроса

Пилот не создал контекст. При `-ngl 99`, `max_len=8192`, на RTX 3050 6 ГиБ
CUDA не смогла выделить `8400.34 MiB` для вычислительного буфера. До генерации,
записи `config.json` и скрытых состояний дело не дошло; оценок пробы нет.
Пропуск основного прогона связан с выделением памяти, а не с измеренной скоростью.

Строки из локального `../pilot_qwen9b_hotpotqa_series_v1.log`:

```text
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 8400.34 MiB on device 0: cudaMalloc failed: out of memory
ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 8808398976
llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
run_batch : failed to create context
```

[Решение по пилоту](../qwen9b_hotpotqa_series_v1.pilot_budget.json) · [флаги запуска](runner.json).
