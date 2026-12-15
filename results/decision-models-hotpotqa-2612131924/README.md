# Результаты: decision-модели на HotpotQA, 2026-12-15

Каталог содержит сохранённые результаты прогона четырёх моделей принятия решений
по 14 генераторам HotpotQA. Протокол, ограничения и сводка — в
`docs/DECISION-MODELS-HOTPOTQA.md`; локальная сверка —
`python pipeline/audit_decision_models.py`.

| путь | что |
|---|---|
| `SUMMARY.md` | полный отчёт: 56 строк, все интервалы, параметры серверов |
| `FINAL.md` | краткий итог |
| `comparison.json` | результаты и интервалы без округления |
| `controls.json` | AUROC и риск пяти baseline-методов по 14 генераторам |
| `manifest.json` | SHA-256 223 файлов, версии окружения, спецификации весов |
| `<model>/budget.json` | оценка полного прогона по пилоту |
| `<model>/serving.json` | журнал запусков: сборка, аргументы, размер, ошибки |
| `<model>/<generator>/scores.jsonl` | по одной строке на пример: три вероятности, `accept`, `hotpot_em`, `row` |
| `<model>/<generator>/result.json` | метрики набора и парные сравнения |
| `<model>/<generator>/log.txt` | журнал воркера по генератору |
| `morning-20261214/`, `morning-20261215/` | утренние срезы отчёта |

Модели: `d1` — Liquid AI d1-omni-600M Q8_0, `td08` — T-Decision-1-0.8B Q4_K_M,
`td4` — T-Decision-1-4B Q4_K_M, `clef` — Cloudflare Clef 27B Q4_K_M.

`manifest.json` также хеширует `server.tgz` и подробные `server.log`, которых здесь
нет: это двоичные сборки и шум `llama-server`. Все 183 файла результатов совпадают
с манифестом; проверка выполняется скриптом сверки.
