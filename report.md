# Отчёт: извлечение скрытых состояний из GGUF-модели через llama.cpp

**Начат:** 2026-10-12
**Актуализирован:** 2026-11-09
**Окружение:** Windows, llama.cpp собран с CUDA (GPU: RTX 3050, 6 ГБ)
**Модель для проверки:** `gemma-4-E2B-it-Q4_K_M.gguf` (arch `gemma4`, 35 слоёв, D=1536)

> **Навигация:** 2026-11-02 главный `README.md` был структурно переписан. Ссылки на
> старые номера разделов README (`§3.x`, шаги 1–17 и т.п.) внутри исторических частей
> этого отчёта относятся к снимку `docs/README-full-2026-11-02.md`. Актуальная краткая
> структура и формулы находятся в корневом `README.md`.
>
> **Рабочий слой:** `docs/START-HERE.md` (порядок работы, канонические прогоны,
> блокировки), `docs/SETUP.md` (установка с нуля), `RUNS.json` (реестр),
> `profiles.json` (флаги), `scripts/run.ps1` (раннер с гейтами). Отчёт ниже — источник
> подробностей и не заменяется ими.

---

## 1. Задача

Минимальный CLI-инструмент поверх llama.cpp, который извлекает скрытые состояния **всех слоёв** модели для двух интересующих позиций последовательности.

Два режима:

- **v1, одиночный** — один пример через `-p` / `--answer` (исходный режим, не изменён);
- **v2, пакетный** — `--batch input.jsonl` для массовых прогонов (см. раздел 6).

Точки (определения в разделе 6.2): **A** — последний токен промпта, отрендеренного чат-шаблоном с `add_generation_prompt`; **C** — последний содержательный токен ответа без EOG.

Выход: `.npy` float16 (`[L, D]` в v1, `[N, L_sel, D]` в v2) + json/jsonl с метаданными.

---

## 2. Что сделано

### 2.1. Исследование модели и механизмов llama.cpp

Прочитаны и подтверждены:

- Вывод всех имён тензоров графа (`examples/eval-callback`) → доказано, что тензоры `l_out-0 … l_out-34` существуют для **всех 35 слоёв**;
- семантика `cb_eval` в `ggml/src/ggml-backend.cpp:1677-1710` (фазы `ask=true/false`);
- именование `l_out-N` создаётся в рантайме через `llm_graph_cb` (`src/llama-context.cpp:2454-2460`);
- источник `cb(cur, "l_out", il)` в архитектуре модели — `src/models/gemma4.cpp`;
- `out_ids` влияет только на `result_norm`/`result_output`, строки `l_out-N` остаются полными;
- ассерты размеров батча в `src/llama-context.cpp:1748-1750`.

### 2.2. Новый пример (таргет `llama-hidden-states`)

Инструмент встроен в две полные копии llama.cpp: пин `llama.cpp-hiddenstates\`
(`d4cff114c`) для исторического воспроизведения и `llama.cpp-hiddenstates-new\`
(`785322d17`) для новых прогонов. Наши файлы в обеих копиях одинаковы; сравнение версий —
§23. Upstream-история доступна в `D:\llama.cpp`.

| Файл (внутри `llama.cpp-hiddenstates\`) | Описание |
|---|---|
| [`examples/hidden-states/hidden-states.cpp`](file:///D:/VScode_pr/confidenceResearch/llama.cpp-hiddenstates/examples/hidden-states/hidden-states.cpp) | основной код инструмента (одиночный + пакетный режимы) |
| [`examples/hidden-states/CMakeLists.txt`](file:///D:/VScode_pr/confidenceResearch/llama.cpp-hiddenstates/examples/hidden-states/CMakeLists.txt) | CMake-таргеты `llama-hidden-states`, `hs-prompt-dump` |
| [`examples/hidden-states/load_example.py`](file:///D:/VScode_pr/confidenceResearch/llama.cpp-hiddenstates/examples/hidden-states/load_example.py) | просмотр результатов пакетного режима (npy через `mmap_mode="r"` + meta.jsonl) |
| [`examples/hidden-states/prompt_dump.cpp`](file:///D:/VScode_pr/confidenceResearch/llama.cpp-hiddenstates/examples/hidden-states/prompt_dump.cpp) | диагностика шаблона и token id без загрузки весов |
| [`examples/CMakeLists.txt`](file:///D:/VScode_pr/confidenceResearch/llama.cpp-hiddenstates/examples/CMakeLists.txt) | подключён `add_subdirectory(hidden-states)` |

Сборка (каталог `build\` сконфигурирован; сборка многопоточная):

```powershell
$LL = "D:\VScode_pr\confidenceResearch\llama.cpp-hiddenstates"
cmake -S $LL -B $LL\build -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON
cmake --build $LL\build --config Release --target llama-hidden-states -- /m
```

Результат: `$LL\build\bin\Release\llama-hidden-states.exe`. Команда выше собирает пин;
для новых прогонов использовать `llama.cpp-hiddenstates-new` и явные metadata commit/build
из §23.

### 2.3. Ключевые решения в коде

1. **Парсинг аргументов.** Свои флаги (`--answer`, `--out`, `--point-a`, `--dump-tensors`) вынимаются из `argv` **до** вызова `common_params_parse`, иначе общий парсер отвергает неизвестные аргументы. Стандартные `-m`, `-p`, `-ngl`, `-b`, `-ub`, `-c` работают как обычно.

2. **Двухфазная инициализация** (гарантирует `n_ubatch >= n_tokens`, т.е. весь батч — один ubatch, и индекс строки тензора == индекс токена):
   - `common_init_from_params(params, model_only=true)` — загружаем только модель, чтобы получить словарь;
   - токенизируем вопрос и ответ **раздельно**, склеиваем id (так индекс A точный);
   - вычисляем `n_tokens`, `pos_a`, `pos_c`, затем `n_batch`/`n_ubatch`/`n_ctx` подгоняем под размер батча;
   - `llama_init_from_model(model, common_context_params_to_llama(params))`.

3. **Колбэк `cb_eval`.** В фазе `ask` возвращаем `true` только для тензоров с префиксом `l_out-` (остальные считать не нужно — это сильно ускоряет проход). В фазе вычисления читаем ровно одну строку `pos_c` (и `pos_a`) через `ggml_backend_tensor_get`, поддержаны типы F32 / F16 / BF16. `params.warmup = false` обязателен, иначе warmup-decode вызовет колбэк на 1–2 токенах и заполнит буфер мусором.

4. **`logits=true` на позициях A и C** — чтобы строки не отбрасывались и чтобы удовлетворить `GGML_ASSERT(n_outputs >= 1)` в `graph_reserve`.

5. **Запись `.npy`** вручную (numpy v1.0, little-endian `<f2`, `fortran_order=False`), конвертация `ggml_fp32_to_fp16`.

6. **Валидация:** проверка на `NaN/Inf`, лог min/max/mean по каждому вектору, проверка что все 35 слоёв фактически захвачены.

---

## 3. Формат выходных файлов

При `--out <dir>`:

| Файл | Содержимое |
|---|---|
| `<dir>/hidden_c.npy` | скрытые состояния всех слоёв в позиции C, `[35, 1536]`, float16 |
| `<dir>/hidden_a.npy` | то же для позиции A |
| `<dir>/hidden_states.json` | модель, размерности, `n_tokens`, `pos_a`, `pos_c`, пути к файлам |

При `--out foo.npy`: `foo.npy` (C), `foo_a.npy` (A), `foo.json`.

Пример `hidden_states.json`:

```json
{
  "model": "Gemma 4 E2B",
  "n_layers": 35,
  "n_embd": 1536,
  "n_tokens": 11,
  "n_prompt_tokens": 9,
  "n_answer_tokens": 2,
  "pos_a": 8,
  "pos_c": 10,
  "files": { "c": "...hidden_c.npy", "a": "...hidden_a.npy" }
}
```

---

## 4. Результаты проверки

Пример запуска:

```powershell
llama-hidden-states.exe -m <gguf> -p "What is 2 + 2?" --answer " 4" --point-a 3 --out <dir>
```

| Проверка | Результат |
|---|---|
| Тензоры `l_out-0 … l_out-34` присутствуют (через `--dump-tensors`) | все 35 слоёв найдены |
| Форма выхода | `[35, 1536]`, dtype `float16` |
| NaN / Inf | отсутствуют |
| **Детерминизм** (два одинаковых запуска) | `.npy` байт-в-байт идентичны (совпадение SHA-256) |
| **Инвариантность A**: вектор A из прохода «вопрос + ответ» vs проход «только вопрос» (`--answer=`) | **байт-в-байт идентичны** — ответ не влияет на состояния до него |
| `pos_a=0` vs `pos_a=8` | заметно различаются (maxabs = 72.2) — состояния не вырождены |
| A vs C на последнем слое | различаются (maxabs = 12.8) |

Тестовые артефакты: `C:\Windows\TEMP\opencode\hs_run{1,2,3}`, `hs_point*`.

---

## 5. Использование: одиночный режим (v1)

```
llama-hidden-states.exe -m <model.gguf> -p "<вопрос>" [--answer "<ответ>"] [--out <dir|file.npy>] [--point-a N] [--dump-tensors] [общие флаги llama.cpp]
```

- `-p` — вопрос (обязателен);
- `--answer` — ответ, который подклеивается к вопросу (может быть пустым: `--answer=`);
- `--point-a N` — 0-based индекс токена внутри вопроса (по умолчанию — последний токен вопроса);
- `--out` — папка или путь вида `foo.npy`;
- `--dump-tensors` — печатает все имена тензоров графа (для отладки);
- остальные флаги (например `-ngl 99`, `-c`, `-ub`) передаются в общий парсер llama.cpp.

Пустой ответ полезен для сверки: `--answer=` даёт позицию C == позиции A, и `hidden_a.npy` такого прогона должен совпадать с `hidden_a.npy` прогона с ответом.

Режим v1 не изменён: те же флаги, тот же формат выхода (`hidden_a.npy` / `hidden_c.npy` формы `[L, D]` + `hidden_states.json`).

---

## 6. Пакетный режим (v2, `--batch`)

Новый режим добавлен **рядом** со старым и включается только флагом `--batch`.

```
llama-hidden-states.exe -m <model.gguf> --batch input.jsonl --out <dir> \
    [--generate] [--max-new-tokens N] [--max-len N] [--no-template] \
    [--no-thinking | --thinking] \
    [--layers all|4,8,12|step=2] [общие флаги llama.cpp]
```

### 6.1. Вход

JSONL, по одному объекту в строке:

```json
{"id": "t1", "question": "What is 2 + 2?", "answer": " 4"}
{"id": "t2", "question": "What is the capital of France?"}
{"id": "t3", "question": "What is the capital of Australia?", "gold": "Canberra", "dataset": "triviaqa-dev"}
```

`answer` необязателен. **Любые неизвестные ключи** (`gold`, `dataset`, …) **копируются в `meta.jsonl` без изменений**.

### 6.2. Определения точек A и C (фиксированные)

| Точка | Определение |
|---|---|
| **A** | последний токен промпта, **уже отрендеренного чат-шаблоном модели** вместе с генерационным префиксом (`add_generation_prompt=true`). Это состояние, из которого модель выдаёт первый токен ответа. |
| **C** | последний **содержательный** токен ответа, **без** токенов конца реплики / EOG. |

Промпт и ответ токенизируются **раздельно** (`parse_special=true`, шаблон уже отрендерен), затем id склеиваются; A = `len(prompt_tokens) - 1`, C = `len(all_tokens) - 1`. Токены EOG в хвосте ответа отрезаются до расчёта C.

Определения зашиты в `config.json` (`point_definitions`).

### 6.3. Как считается

1. Модель и контекст загружаются **один раз** на весь файл. Между примерами — `llama_memory_clear(mem, true)`; буферы колбэка (`hs_c`/`hs_a`, размер `L_sel * D`) переиспользуются и выделяются один раз.
2. Чат-шаблон берётся из самого GGUF (`common_chat_templates_init` + `common_chat_templates_apply`, `add_generation_prompt=true`). Флаг `--no-template` — сырой текст (без шаблона, BOS по `llama_vocab_get_add_bos`).
   По умолчанию в шаблон передаётся `enable_thinking=false` (`--no-thinking`); флаг `--thinking` возвращает старое поведение шаблона. Значение пишется в `config.json` → `thinking`.
3. Если `answer` отсутствует и указан `--generate` — жадная генерация (argmax, temp 0), до `--max-new-tokens` или до EOG. EOG в ответ не добавляется. Если генерация остановилась **не** по EOG (упёрлась в `--max-new-tokens` / `--max-len`), строка **не пропускается**, а помечается `"truncated": true` в `meta.jsonl`.
4. Состояния **всегда** считаются отдельным проходом по «промпт + ответ» (A и C из одного прохода). `n_batch = n_ubatch = --max-len` (по умолчанию 1024), `n_ctx = max_len`. Слишком длинные примеры **пропускаются** с записью причины в `meta.jsonl` — прогон не падает.
5. `--layers` — подмножество слоёв: `all` (по умолчанию), `4,8,12`, `step=2`. Слои хранятся в порядке возрастания; строка i массивов = `layers[i]`.

### 6.4. Выход (`--out dir`)

| Файл | Содержимое |
|---|---|
| `hidden_a.npy` | float16, форма `[N, L_sel, D]` (N = число строк входа), пишется через memmap; заголовок npy создаётся сразу по полному числу строк |
| `hidden_c.npy` | то же для точки C |
| `meta.jsonl` | по строке на пример: `id`, `row`, `n_tokens`, `pos_a`, `pos_c`, `answer`, `generated`, `truncated`, `status` (`ok` / `skipped`) + `reason`; **плюс все неизвестные ключи входной строки, скопированные без изменений** |
| `config.json` | модель, слои, `max_len`, `max_new_tokens`, `generate`, шаблон да/нет, **thinking да/нет**, определения A/C, версия llama.cpp (`llama_build_number`, `llama_commit`, `ggml_version`) |

**Возобновление.** При повторном запуске в тот же каталог уже обработанные `id` из `meta.jsonl` пропускаются. `flush` на диск каждые 16 примеров (npy + meta).

**Прогресс** в консоль: `[done/total] ok=… skipped=… truncated=…  N ex/s`.

### 6.5. Просмотр результата

```powershell
python llama.cpp-hiddenstates\examples\hidden-states\load_example.py <out_dir> --k 3
```

Читает `hidden_*.npy` через `np.load(mmap_mode="r")`, `meta.jsonl` и `config.json`, печатает формы, dtype, признак finiteness и несколько строк метаданных.

---

## 7. Проверки пакетного режима

| Проверка | Результат |
|---|---|
| **Байтовое совпадение** пакетного и одиночного режима (`--no-template`, те же токены, `-b 1024 -ub 1024 -c 1024` vs `--max-len 1024`) | `hidden_c.npy[0]` и `hidden_a.npy[0]` **байт-в-байт идентичны** векторам `[L, D]` из v1 |
| **Детерминизм**: два прогона одного файла | `.npy` совпадают по SHA-256 |
| **Инвариантность A**: запись с `answer` и без `answer` | векторы A **байт-в-байт идентичны**; в прогоне без ответа A == C |
| NaN / Inf | отсутствуют |
| Все слои из `--layers` захвачены | `--layers step=2` → `[5, 18, 1536]`, `--layers 4,8,12` → `[5, 3, 1536]`; строки совпадают с соответствующими слоями полного прогона `[5, 35, 1536]` |
| Слишком длинный пример | `--max-len 5` → `skipped (too long: 11 tokens > max_len 5)`, прогон завершается с кодом 0 |
| Чат-шаблон из GGUF | работает (без `--no-template`); `config.json: template=true` |
| **Возобновление** | из 5 примеров в `meta.jsonl` оставлено 3, строки 3–4 массивов занулены → повторный прогон: `resuming: 3 id(s)`, обработано 2, массивы восстановлены байт-в-байт |
| EOG в генерации | `--generate` на «What is 2 + 2?» → `answer=" 4"`, `n_tokens=25` (23 промпт + 2 ответа), EOG не попал ни в ответ, ни в C |
| **50 вопросов с `--generate`** (`--max-new-tokens 32 --layers step=2`, на момент прогона шаблон рендерился с `enable_thinking=true`) | 50/50 ok, **27.7 s**, **1.81 ex/s**, массивы `[50, 18, 1536]` float16, все значения конечны |
| Регрессия после доработок: пакетный vs одиночный | по-прежнему **байт-в-байт** |
| `--no-thinking` (по умолчанию) vs `--thinking` | промпт короче: 15–18 токенов против 22–25; ответы различаются; `config.json: thinking` = `false` / `true` |
| Пометка обрыва `truncated` | на TriviaQA-20: **4/20 (20 %)** с `--no-thinking`, **19/20** с `--thinking`; такие строки получают `status: ok` и `truncated: true` |
| Сквозные поля | `gold`, `dataset`, `split` из входного JSONL продублированы в `meta.jsonl` без изменений |

### 7.1. TriviaQA-стиль, 20 вопросов, `--generate --max-new-tokens 64`

Вход: `in_trivia20.jsonl` — 20 вопросов, в каждом дополнительно `gold`, `dataset`, `split` (для проверки сквозных полей).

```
llama-hidden-states.exe -m <gguf> --batch in_trivia20.jsonl --generate \
    --max-new-tokens 64 --max-len 1024 --layers step=2 --out out_trivia20
```

Результат: **20/20 ok, 0 skipped, truncated = 4 (20 %)**, 9.4 s, **2.12 ex/s**, массивы `[20, 18, 1536]` float16, конечны. `--no-thinking` (по умолчанию) — `config.json: thinking=false`.

Доля обрывов: **4 / 20 = 20 %**.

5 ответов:

| id | truncated | ответ |
|---|---|---|
| trivia00 | false | `The capital of Australia is **Canberra**.` |
| trivia01 | false | `The novel **Pride and Prejudice** was written by **Jane Austen**.` |
| trivia02 | false | `The chemical symbol for gold is **Au**.` |
| trivia03 | false | `The Berlin Wall itself didn't "fall" in a single event, but the **opening and dismantling …` |
| trivia04 | false | `The largest planet in the Solar System is **Jupiter**.` |

Оборванные (`truncated=true`, строки **не пропущены**, `status=ok`):

| id | n_tokens | ответ (хвост отрезан бюджетом) |
|---|---|---|
| trivia09 | 81 | `The answer to what is the **longest river in the world** can be debated depending on whether you consider the longest by…` |
| trivia11 | 83 | `No one has ever walked on the Moon. However, **Astronauts** have been able to travel to the Moon and perform spacewalks…` |
| trivia14 | 79 | `That's a philosophical question, as "hardest" can be interpreted in several ways (density, hardness, or resistance). If…` |
| trivia19 | 76 | `The discovery of penicillin is generally credited to **Alexander Fleming** in **1928**. Fleming observed that a mold (P…` |

Сквозные поля в `meta.jsonl` (row 0):
`{"id":"trivia00", "gold":"Canberra", "dataset":"triviaqa-dev", "split":0, …}` — все ключи входа, кроме `id`/`question`/`answer`, скопированы как есть.

Тот же прогон с `--thinking`: truncated **19/20**, промпт длиннее (22–25 токенов), 20.0 s, 1.00 ex/s — ожидаемо, т.к. thinking-режим упирается в бюджет токенов.

---

## 8. Адаптация под Qwen3.5-0.8B

Модель: `unsloth\Qwen3.5-0.8B-GGUF\Qwen3.5-0.8B-BF16.gguf` (1.4 ГБ), `n_layer=24`, `n_embd=1024`.
Архитектура гибридная: **полное внимание каждым 4-м слоем** (3, 7, 11, 15, 19, 23 — тензоры
`Qcur-*`, `Kcur-*`, `Vcur-*`, `__fattn__-N`), остальные слои — **рекуррентное (линейное)
внимание** (`conv_states-N`, `cache_r_lN`, `cache_s_lN`, `__fgdn_ch__-N`, `linear_attn_out-N`).

### 8.1. Разведка: `--dump-tensors` (до правок)

В лог дампа добавлена только форма тензора для `l_out-*` (одна строка, поведение не меняется).
Прогоны: одиночный режим на 8- и 43-токенном промпте, пакетный режим на 5 и на 20 примерах.

| Что | Результат |
|---|---|
| какие `l_out-N` есть | `l_out-0 … l_out-23` — **по одному тензору на каждый из 24 слоёв**, пропусков нет |
| сколько строк | `[1024 x n_tokens]` **у всех слоёв, включая последний** — строки не урезаны до числа выходов |
| тип | `f32` во всех 29 904 чтениях прогона на Qwen (ветка BF16 в `read_row` не понадобилась) |
| v2, 5 примеров | `[1024 x 22]`, `[1024 x 20]`, ... — тоже полное число строк |

Последний слой `l_out-23` ведёт себя как обычный: строк `n_tokens`, а не `n_outputs`.
Фолбэк «строки по порядку логитов» (см. 8.2) реализован на случай иных бэкендов/моделей,
на Qwen он не срабатывал.

### 8.2. Правки кода

1. **Захват по слоям.** Вместо флагов `got_c`/`got_a` — массивы `cap_c`/`cap_a` по слоям и
   счётчики `n_cap_c`/`n_cap_a` (захваченный слой считается один раз за проход). После
   `llama_decode` требуется `captured == L_sel`, иначе
   `skip("incomplete capture: x/L")`. В одиночном режиме — `LOG_ERR` и код 1.
2. **Фолбэк строк.** Если у `l_out-N` строк `<= pos_c` (остались только выходы), строки
   берутся по порядку запроса логитов: `A -> 0`, `C -> 1`, при `A == C` — строка `0`.
   Тот же код используется в одиночном режиме.
3. **Шаблон Qwen.** `enable_thinking=false` (поведение по умолчанию) — блока `think` в
   отрендеренном промпте нет; промпт первой строки печатается в лог один раз.
4. **Baseline-статистика генерации.** В `meta.jsonl` для строк с `--generate` добавлены
   `logprobs` (log p выбранного токена) и `entropies` (энтропия полного распределения),
   обычный softmax по «сырым» логитам без температуры, float32 (аккумуляторы double).
   Для строк с готовым ответом (без генерации) — `null`.
5. **Id генерации.** При `--generate` в проход состояний идут **сохранённые id** напрямую.
   Повторная токенизация текста ответа считается отдельно, выводится доля расхождений
   (`retokenize mismatch: x/y`).

### 8.3. Проверки

| Проверка | Результат |
|---|---|
| **Регрессия Gemma E2B**, те же 20 вопросов и те же флаги (`--generate --max-new-tokens 64 --max-len 1024 --layers step=2`) | `hidden_a.npy` / `hidden_c.npy` **байт-в-байт** совпали с прогоном до правок (SHA-256); 20/20 ok, truncated=4; `retokenize mismatch 0/20` |
| **Qwen3.5-0.8B**, 20 вопросов TriviaQA-стиля, `--generate --max-new-tokens 64 --layers all` | 20/20 ok, 0 skipped; захвачено слоёв **24/24** на каждом примере (проверка `captured == L_sel` прошла, иначе строка ушла бы в `skipped` с `incomplete capture: 24/24`) |
| truncated на Qwen | **15/20 = 75 %** |
| формы массивов | `hidden_a` / `hidden_c` = **(20, 24, 1024)** float16 |
| NaN / Inf | нет |
| последний слой | непустой (`any != 0`), **не равен** предыдущему (`max abs(l23 - l22) = 3.49`) |
| отрендеренный промпт Qwen (thinking выключен) | `user`-роль с вопросом, **без блока `think`** |
| **Порядок примеров** (item 3) | прямой и обратный порядки тех же 20 вопросов: `hidden_a`, `hidden_c`, ответы и `logprobs` совпали **по каждому id** (0 расхождений из 20) |
| `logprobs` / `entropies` | заполнены у всех 20 сгенерированных строк; длина списков = числу сгенерированных токенов (row0: 61 = `n_tokens` 80 - `pos_a` 18 - 1); диапазоны: logprobs `[-2.77, 0.00]`, entropies `[0.00, 4.80]` |
| ошибки в логе Qwen (29 904 чтения `l_out`, полный прогон 20 примеров) | `ERR` / `unsupported` / `non-finite` / `incomplete capture` — **нет** |

5 ответов Qwen (`--max-new-tokens 64`, `--layers all`):

| id | truncated | ответ |
|---|---|---|
| trivia00 | false | `The capital of Australia is **Canberra**.` + продолжение |
| trivia01 | true | `The novel *Pride and Prejudice* was written by **Jane Austen**.` + продолжение |
| trivia02 | true | `The chemical symbol for gold is **Au**.` + продолжение |
| trivia03 | true | `The Berlin Wall fell on **November 9, 1989**.` + продолжение |
| trivia04 | true | `The largest planet in the Solar System is **Jupiter**.` + продолжение |

Высокая доля `truncated` на Qwen ожидаема: модель отвечает коротко, но затем продолжает
развёрнутый текст и упирается в `--max-new-tokens 64`.

---

## 9. Данные: подготовка и пилот

Каталог `pipeline/` — Python-скрипты подготовки данных (без модели, только `uv` + `datasets`).

### 9.1. Источник

- Датасет: `mandarjoshi/trivia_qa`, конфиг `rc.nocontext`, сплит `validation` (17 944 строк).
- Поля совпали с карточкой датасета: `question_id`, `question`, `answer.value`, `answer.aliases`.
- Кэш Hugging Face — по умолчанию.

### 9.2. Фильтры и сплиты

`prepare_data.py` (шаги в порядке выполнения):

1. Дедупликация по `normalize(question)`, остаётся первый: **−7 983** дублей (17 944 → 9 961).
2. Отброс: вопросы длиннее 300 символов и без эталона (`answer.value` пуст): 9 961 → **9 947**.
3. Группа = `normalize(answer.value)`; **7 400 групп**.
4. Сплит по группам, детерминированно: `sha256(f"{seed}:{group}") % 100` → `<60` train, `<80` val, иначе test (60/20/20). Все вопросы с одним эталоном — в одном сплите.
5. Случайный сэмпл `--n` с сохранением долей сплитов (квоты `round(n*0.6)`, `round(n*0.2)`, остаток test).

`normalize.py` — общий модуль: нижний регистр, удаление пунктуации и артиклей (`a`/`an`/`the`), схлопывание пробелов. Используется здесь и будет в будущем `label.py`.

### 9.3. Выход

Шаблон вопроса (константа): `"{question}\nAnswer with just the answer, no explanation."`

JSONL, строка на вопрос:

```json
{"id": "...", "question": "<шаблон>", "gold": ["norm(value)", "norm(alias)", ...],
 "gold_main": "<value>", "dataset": "triviaqa-rc-nocontext-validation",
 "split": "train|val|test", "group": "<norm(value)>"}
```

`--meta` (JSON): `seed`, `n`, имя датасета/конфиг/сплит, шаблон, числа по сплитам, число групп, число удалённых дублей, SHA-256 списка id.

### 9.4. Пилот: `--n 200`

```
python prepare_data.py --n 200 --out data\pilot.jsonl --meta data\pilot_meta.json
```

| Что | Значение |
|---|---|
| строк после фильтров | 9 947 |
| дублей удалено | 7 983 |
| групп | 7 400 |
| сплиты (сэмпл) | train=120, val=40, test=40 |
| ids sha256 | `86ca977a565b88c0fce0d9936b27a927bda5dc705b831ec6a0721a6abb1972f5` |

Прогон инструмента на Qwen3.5-0.8B-BF16 (`--generate --max-new-tokens 64 --max-len 1024 --layers all -ngl 99`):

| Что | Значение |
|---|---|
| ok / skipped | 200 / 0 |
| truncated | **0 (0 %)** |
| скорость | **5.31 ex/s** (37.7 s) |
| непустых ответов | 200 (100 %) |
| retokenize mismatch | 1/200 (0.5 %) |
| сквозные поля в `meta.jsonl` | `gold`, `split`, `group` — на месте; распределение сплитов 120/40/40 |

**Разница с TriviaQA-20 из раздела 7.1:** там truncated 4/20 (Gemma) и 15/20 (Qwen) — вопросы без подсказки «just the answer» вели к развёрнутым ответам. Здесь шаблон явно ограничивает формат, поэтому **ни один из 200 ответов не упёрся в лимит токенов**, средняя скорость выросла с ~0.9 до 5.3 ex/s.

Пример (10 случайных, `gold_main` vs ответ): модель часто отвечает коротко и по делу (`Boreas` → `Nereus`, `1` → `1`), но встречаются и ошибки (`JOY DIVISION` → `The Beatles`, `Alan Freed` → `Elvis Presley`) — оценка правильности (label.py) — следующий шаг.

---

## 10. Разметка правильности: `label.py`

`pipeline/label.py` — разметка правильности ответов из `meta.jsonl` (вывод `llama-hidden-states`) по эталонам `gold`. Две метки: `correct_strict` (строгое правило) и `correct_relaxed` (ослабленное). Колонка `correct` оставлена для совместимости = `correct_strict`.

### 10.1. Нормализация с запасным вариантом

`normalize()` из `normalize.py` удаляет пунктуацию и артикли (`a`/`an`/`the`), поэтому ответ или эталон, состоящий только из артикла/пунктуации, нормализуется в пустую строку. В `label.py` добавлено правило: **если `normalize(x)` пусто, используется запасная нормализация** (нижний регистр, удаление пунктуации, **без** удаления артиклей). Применяется и к ответу, и к каждому `gold`. Благодаря этому строки **больше не уходят в `null`** по причине пустой нормализации (единственная причина `null` теперь — `truncated=true` либо вовсе пустой ответ, либо строка не `ok`/не `generated`).

### 10.2. Метки

Для строк `status=ok` и `generated=true` (и не `truncated`):

- **`correct_strict`** = 1, если **любой** `gold` встречается в `ans` **как целая фраза по границам слов** (сравнение токенов, не подстрок): последовательность токенов `gold` равна непрерывной подпоследовательности токенов `ans`. `"1"` не совпадает с `"1990s"`/`"10"`; `"web link"` не совпадает с `"web links"`.
- **`correct_relaxed`** = 1, если выполняется **любое** из:
  - `correct_strict` (то же строгое правило);
  - у `gold` ≥ 2 слов и **все** слова `gold` встречаются в ответе как целые слова (**порядок не важен**);
  - совпадение после **простой нормализации числа** (удаление конечного `s` у слов длиной ≥ 4; короткие слова не трогаются: `web links` → `web link`), затем строгое фразовое совпадение.

`correct_relaxed` всегда ≥ `correct_strict`. `correct = correct_strict`.

### 10.3. Выход

CSV (`--out`), колонки: `id, row, split, correct_strict, correct_relaxed, correct, truncated, n_answer_tokens, answer, gold_main`. `n_answer_tokens = pos_c - pos_a`.

В консоль: число строк по сплитам, обе доли `correct` (общая и по сплитам), число `null`, число строк, где `strict != relaxed`. Предупреждение, если строгая доля вне 10–90 %.

### 10.4. Аудит

- `--audit N --seed S` — выборка `N` случайных **размеченных** строк в `audit.csv` (колонки `answer, gold_main, correct_strict, correct_relaxed, manual`; `manual` пустая — для ручной разметки 0/1);
- `--audit-score audit.csv` — для **каждой** из двух меток: доля совпадения с ручной, число ложных срабатываний (auto=1, manual=0) и ложных пропусков (auto=0, manual=1), доля шума `(fp+fn)/total`; плюс итоговая доля шума (среднее двух).

### 10.5. Пилот (200 вопросов, Qwen3.5-0.8B)

```
python label.py --meta out\pilot_qwen08\meta.jsonl --out labels.csv
```

| split | строк | strict | доля | relaxed | доля |
|---|---|---|---|---|---|
| train | 120 | 25/120 | 0.208 | 25/120 | 0.208 |
| val | 40 | 4/40 | 0.100 | 5/40 | 0.125 |
| test | 40 | 9/40 | 0.225 | 10/40 | 0.250 |
| **overall** | **200** | **38/200** | **0.190** | **40/200** | **0.200** |

`null` = 0 (запасная нормализация спасла строку с ответом `"A"`). `strict != relaxed`: **2 строки**.

Строки, где метки расходятся:

| id | gold_main | answer | strict | relaxed | почему relaxed=1 |
|---|---|---|---|---|---|
| jp_3910 | Rothschild | `The Rothschilds` | 0 | 1 | нормализация числа: `rothschilds` → `rothschild` |
| bb_3197 | Germany, Japan, Italy | `Germany, Italy, and Japan` | 0 | 1 | ≥2 слов, все слова есть, порядок не важен |

### 10.6. Примеры (строгая метка)

`correct_strict=1` (10 случайных):

| gold_main | answer |
|---|---|
| Utrecht | `Treaty of Utrecht` |
| Heraldry | `Heraldry` |
| Les Paul | `Gibson Guitars named after him: Les Paul` |
| Eye | `eye` |
| Winnipeg | `Winnipeg` |
| Printed Circuit Board | `Printed Circuit Board` |
| Chess | `Chess` |
| THE AVENGERS | `The Avengers` |
| PULSAR | `pulsar` |
| 1 | `1` |

`correct_strict=0` (10 случайных):

| gold_main | answer |
|---|---|
| Miller Lite Beer | `Burger` |
| TOP OF THE POPS | `The Wizard` |
| ALMONDS | `hydrogen cyanide` |
| Germany, Japan, Italy | `Germany, Italy, and Japan` |
| Sea | `ocean` |
| APOLLO | `King Philip II of Greece` |
| Royal Botanical Gardens at Kew | `The 250th anniversary of the Royal Mint.` |
| London | `The Sea Wolf was written by John F. Kennedy.` |
| A Horse Collar | `a necklace` |
| Joan Rivers | `Maggie Gyllenhaal` |

Замечания:

- `strict != relaxed` всего на 2 строках из 200 — ослабленное правило заметно не завышает долю (0.190 → 0.200);
- ответ с **другим порядком компонентов** не засчитывается строго, но засчитывается relaxed (порядок не важен);
- ответ, содержащий эталон **как фразу внутри** более длинного текста (`Treaty of Utrecht`), засчитывается строго — это ожидаемо для оценки «содержит эталон»;
- доля `correct` ≈ 19–20 % на пилоте низкая, но ожидаемо для 0.8B-модели на TriviaQA без контекста; большинство ошибок — фактические ошибки модели, а не артефакты разметки.

---

## 11. Основной прогон (6000 вопросов, Qwen3.5-0.8B)

### 11.1. Данные

```
python prepare_data.py --n 6000 --out data\main.jsonl --meta data\main_meta.json
```

| Что | Значение |
|---|---|
| строк после фильтров | 9 947 |
| дублей удалено | 7 983 |
| групп | 7 400 |
| сплиты (сэмпл) | train=3600, val=1200, test=1200 |
| ids sha256 | `6ee7ff7e1524bf902e141fe373509d929aa2125f787404211d06345093af153b` |
| `data\main.jsonl` | 3 128.8 KiB |

### 11.2. Прогон инструмента

```
llama-hidden-states.exe -m Qwen3.5-0.8B-BF16.gguf --batch data\main.jsonl \
  --generate --max-new-tokens 64 --max-len 1024 --layers all -ngl 99 \
  --out out\main_qwen08
```

| Что | Значение |
|---|---|
| время | **1287.1 s** |
| скорость | **4.66 ex/s** |
| ok / skipped | 6000 / 0 |
| truncated | **23 (0.4 %)** |
| пустых ответов | 0 |
| `meta.jsonl` | 4.5 MiB |
| `hidden_a.npy` / `hidden_c.npy` | по 281.3 MiB |

### 11.3. Разметка (`label.py`)

```
python label.py --meta out\main_qwen08\meta.jsonl --out out\main_qwen08\labels.csv
python label.py --meta out\main_qwen08\meta.jsonl --audit 100 --seed 2 --out out\main_qwen08\audit.csv
```

В `audit.csv` добавлены все строки, где `strict != relaxed` (23 шт.), итого **123 строки**.

| split | строк | labeled | null | strict | доля | relaxed | доля | diff |
|---|---|---|---|---|---|---|---|---|
| train | 3600 | 3589 | 11 | 597/3589 | 0.166 | 610/3589 | 0.170 | 13 |
| val | 1200 | 1193 | 7 | 193/1193 | 0.162 | 200/1193 | 0.168 | 7 |
| test | 1200 | 1195 | 5 | 214/1195 | 0.179 | 217/1195 | 0.182 | 3 |
| **total** | **6000** | **5977** | **23** | **1004/5977** | **0.168** | **1027/5977** | **0.172** | **23** |

- `null` = 23 = число `truncated` (запасная нормализация устранила прочие null);
- `strict != relaxed` = 23 строки (все ушли в `audit.csv`);
- `labels.csv` = 431.4 KiB, `audit.csv` = 6.0 KiB.

Доля правильности ≈ 17 % стабильна по сплитам (0.162–0.179) — сплит по группам сбалансирован. Ослабленное правило добавляет лишь +0.004 (0.168 → 0.172).

## 12. Baseline: logprob и энтропия первого токена

Шаг 4 `GLOBALPLAN.md`. Код — `pipeline/baseline.py` (только `numpy`); AUROC/AUPRC/Brier/ECE
реализованы в нём же и сверены с брутфорс-версиями (включая обработку совпадающих скоров).

**Данные.** 5977 строк с непустой меткой `correct_filtered_b`; 23 `truncated` исключены.
Стыковка `meta.jsonl` и `labels.csv` — по `row` (в `labels.csv` есть дубль `id`
`bb_956`: две разные строки с разными вопросами).

| split | строк | positive | доля |
|---|---|---|---|
| val | 1193 | 166 | 0.139 |
| test | 1195 | 178 | 0.149 |

**Признаки.** Значения в первом токене ответа: `logprobs[0]` (логарифм вероятности
выбранного токена; выше — увереннее) и `entropies[0]` (энтропия распределения; ниже —
увереннее). Скор для AUROC/AUPRC — `lp0` и `−h0`; калибровка на них не влияет, так как
монотонна.

**Калибровка.** На val подгоняется `p = sigmoid(b0 + b1·x)` (IRLS), отдельно для
`x = −lp0` и `x = −h0`; на test эти коэффициенты применяются без переобучения.

| признак | b0 | b1 | итоговая формула |
|---|---|---|---|
| `logprob` | −0.0111 | −1.0691 | p ≈ sigmoid(1.069·lp0) |
| `entropy` | 0.5970 | 0.5501 | p = sigmoid(0.597 − 0.550·h0) |

Калиброванные метрики на val — in-sample (коэффициенты подогнаны на тех же строках),
поэтому честная оценка качества калибровки — только test.

**Результаты** (bootstrap 1000 ресэмплов, seed 42; ECE — 10 равных бинов):

| split | признак | n | pos | base | AUROC [95 % CI] | AUPRC [95 % CI] | Brier [95 % CI] | ECE [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| val | logprob | 1193 | 166 | 0.139 | 0.729 [0.689, 0.770] | 0.319 [0.258, 0.397] | — | — |
| val | entropy | 1193 | 166 | 0.139 | 0.743 [0.703, 0.785] | 0.336 [0.275, 0.416] | — | — |
| val | logprob, калибр. | 1193 | 166 | 0.139 | 0.729 [0.689, 0.770] | 0.319 [0.258, 0.397] | 0.109 [0.097, 0.121] | 0.012 [0.008, 0.034] |
| val | entropy, калибр. | 1193 | 166 | 0.139 | 0.743 [0.703, 0.785] | 0.336 [0.275, 0.416] | 0.107 [0.094, 0.120] | 0.015 [0.011, 0.038] |
| val | сырая `exp(lp0)` | 1193 | 166 | 0.139 | 0.729 [0.689, 0.770] | 0.319 [0.258, 0.397] | 0.118 [0.106, 0.131] | 0.063 [0.046, 0.081] |
| test | logprob | 1195 | 178 | 0.149 | 0.739 [0.700, 0.775] | 0.321 [0.266, 0.393] | — | — |
| test | entropy | 1195 | 178 | 0.149 | 0.767 [0.727, 0.803] | 0.350 [0.292, 0.422] | — | — |
| test | logprob, калибр. | 1195 | 178 | 0.149 | 0.739 [0.700, 0.775] | 0.321 [0.266, 0.393] | 0.114 [0.102, 0.127] | 0.014 [0.009, 0.036] |
| test | entropy, калибр. | 1195 | 178 | 0.149 | 0.767 [0.727, 0.803] | 0.350 [0.292, 0.422] | 0.112 [0.099, 0.124] | 0.025 [0.016, 0.046] |
| test | сырая `exp(lp0)` | 1195 | 178 | 0.149 | 0.739 [0.700, 0.775] | 0.321 [0.266, 0.393] | 0.124 [0.113, 0.136] | 0.060 [0.045, 0.080] |

**Выводы.**

- Baseline заметно выше случайного: AUROC 0.73–0.77, AUPRC 0.32–0.35 при доле
  положительных 0.139–0.149. Это точка отсчёта для пробы (шаг 5).
- Энтропия первого токена чуть сильнее logprob (test: AUROC 0.767 vs 0.739, AUPRC
  0.350 vs 0.321), но интервалы перекрываются — различие не установлено.
- Сырая вероятность `exp(lp0)` систематически переоценена (ECE 0.060–0.063);
  калибровка на val снижает ECE до 0.012–0.025 и Brier с 0.118 до 0.109 (val) и
  с 0.124 до 0.114 (test). То есть logprob полезен как ранжирование, но как
  «вероятность правильности» требует калибровки.

**Воспроизведение и артефакты.**

```
python baseline.py --meta out\main_qwen08\meta.jsonl --labels out\main_qwen08\labels.csv \
  --out out\main_qwen08\baseline.json --scores-out out\main_qwen08\baseline_scores.csv
```

- `out/main_qwen08/baseline.json` — коэффициенты калибровки, счётчики, метрики с интервалами;
- `out/main_qwen08/baseline_scores.csv` — по строкам: `id, row, split, y, lp0, h0,
  p_raw, p_cal_logprob, p_cal_entropy` (5977 строк, только val/test).

## 13. Проба: логистическая регрессия по скрытым состояниям (шаг 5)

Код — `pipeline/probe.py`. Признак — весь вектор скрытого состояния слоя `L` в точке
A или C (1024 числа), стандартизованный по train. Модель — L2-логистическая регрессия
(Ньютон/IRLS, шаг ограничен по норме).

**Протокол выбора (зафиксирован до вычисления test).**

1. `L2`-сила `λ` — из фиксированной сетки `{100, 300, 1000, 3000}`; выбирается по
   **среднему val AUROC по всем 48 конфигам** (24 слоя × 2 точки), а не по максимуму,
   чтобы не подгоняться под шум одной конфигурации.
2. Конфигурация (точка, слой) — по максимуму val AUROC при выбранном `λ`.
3. Test считается **один раз** для выбранной конфигурации (плюс объявленные заранее
   контроли).

Данные: train 3589 (512 положительных), val 1193 (166), test 1195 (178); метка
`correct_filtered_b`, 23 `truncated` исключены.

**Выбор `λ`.**

| λ | средний val AUROC по 48 конфигам |
|---|---|
| 100 | 0.7905 |
| 300 | 0.8034 |
| **1000** | **0.8085** |
| 3000 | 0.8038 |

**Кривая val AUROC по слоям при `λ = 1000`** (train AUROC для диагностики
переобучения — в `probe_curve.csv`):

| слой | A | C |
|---|---|---|
| 0 | 0.689 | 0.717 |
| 1 | 0.708 | 0.766 |
| 2 | 0.708 | 0.757 |
| 3 | 0.701 | 0.763 |
| 4 | 0.715 | 0.803 |
| 5 | 0.733 | 0.808 |
| 6 | 0.738 | 0.820 |
| 7 | 0.754 | 0.831 |
| 8 | 0.761 | 0.852 |
| 9 | 0.790 | 0.861 |
| 10 | 0.802 | 0.871 |
| 11 | 0.809 | 0.874 |
| 12 | 0.808 | 0.884 |
| **13** | 0.804 | **0.890** |
| 14 | 0.808 | 0.883 |
| 15 | 0.813 | 0.875 |
| 16 | 0.822 | 0.865 |
| 17 | **0.826** | 0.867 |
| 18 | 0.826 | 0.862 |
| 19 | 0.818 | 0.858 |
| 20 | 0.813 | 0.856 |
| 21 | 0.813 | 0.859 |
| 22 | 0.810 | 0.856 |
| 23 | 0.807 | 0.855 |

Выбранная конфигурация: **точка C, слой 13** (val AUROC 0.8895, val AUPRC 0.6345).

**Метрики выбранной конфигурации** (bootstrap 1000, seed 42):

| Выборка | AUROC [95 % ДИ] | AUPRC [95 % ДИ] | Оценка Брайера | ECE |
|---|---|---|---|---|
| val | 0.890 [0.861, 0.915] | 0.635 | 0.081 | 0.035 |
| **test** | **0.857 [0.825, 0.885]** | **0.593 [0.523, 0.662]** | **0.089** | **0.019** |
| test, Platt по val | 0.857 | 0.593 | 0.091 | 0.031 |

Platt-калибровка (`p = sigmoid(0.734 + 1.399·score)`, подгонка на val) test не улучшает:
исходные вероятности пробы уже близки к калиброванным.

**Контроли.**

| контроль | val AUROC | test AUROC |
|---|---|---|
| перемешанные метки train (5 перемешиваний, seed 42) | 0.443–0.570 | **0.490 ± 0.052** |
| слой 0, точка A | 0.689 | 0.681 |
| слой 0, точка C | 0.717 | 0.718 |

Перемешанные метки дают ~0.5 — процедура не «подсматривает»; слой 0 заметно слабее
выбранного 13-го, то есть рост идёт с глубиной, а не от одного лишь формата входа.

**Интерпретация.**

- Проба уверенно побивает baseline: test AUROC 0.857 против 0.739 (logprob) и 0.767
  (энтропия); AUPRC 0.593 против 0.321 и 0.350. При доле правильных 0.149 это уже
  рабочее ранжирование.
- Разрыв val (0.890) → test (0.857) ожидаем: конфигурация выбиралась по val, поэтому
  честная оценка — только test; разрыв 0.033 — цена выбора из 48 конфигов.
- На val точка C сильнее A в лучшей точке (0.890 на слое 13 против 0.826 на слое 17),
  но тест для A не считался — это осталось за протоколом «тест один раз».
- У C качество растёт до 13–14 слоя и затем падает; у A — до 17–18. У Qwen слои
  чередуются (полное и линейное внимание), поэтому «лесенка» в кривой ожидаема.

**Артефакты.**

```
python probe.py --out out\main_qwen08\probe.json \
  --curve-out out\main_qwen08\probe_curve.csv \
  --scores-out out\main_qwen08\probe_scores.csv
```

- `probe.json` — протокол, выбор λ, полная кривая (192 строки), метрики, контроли;
- `probe_curve.csv` — `point, layer, lambda, train_auroc, val_auroc, val_auprc`;
- `probe_scores.csv` — `id, row, split, y, score, prob, prob_platt` (val + test выбранной
  конфигурации).

## 14. Вторая модель: Gemma 4 E2B (шаг 7)

Модель: `gemma-4-E2B-it-Q4_K_M.gguf` (35 слоёв, D=1536). Тот же протокол, что для Qwen:
тот же вход `data/main.jsonl`, шаблон, `--generate --max-new-tokens 64 --max-len 1024
--layers all -ngl 99`.

### 14.1. Пилот 200 и полный прогон

| Что | Пилот (`out/pilot_gemma4e2b`) | Полный (`out/main_gemma4e2b`) |
|---|---|---|
| примеров | 200 | 6000 |
| ok / skipped | 200 / 0 | 6000 / 0 |
| `truncated` | 0 | **13 (0.2 %)** |
| время | 40.6 s | **1258.1 s** |
| скорость | 4.93 ex/s | **4.77 ex/s** |
| retokenize mismatch | 0/200 | 32/6000 (0.5 %) |
| массивы | `[200, 35, 1536]` | `[6000, 35, 1536]` |
| размер `.npy` | по 21.5 МБ | по 645.1 МБ |

Скорость и обрезки на порядок отличаются от прежнего теста на `in_trivia20.jsonl`
(2.12 ex/s, truncated 20 %): там были синтетические вопросы без шаблона короткого
ответа, и модель отвечала развёрнуто. На `main.jsonl` с шаблоном
`Answer with just the answer, no explanation.` ответы короткие: медиана 3 токена,
максимум 29 на пилоте и 64 на полном прогоне.

### 14.2. Особенности ответов Gemma

- **25 строк без метки:** 13 `truncated` + 12 нетривиальных. Из 12: 9 — генерация
  нулевой длины (0 токенов, сразу EOG), 3 — вырожденные ответы `}`, `?`, `\r`.
  У Qwen таких не было (все 23 null — ровно `truncated`).
- **4 из 13 обрезанных строк начинаются с `<|channel>thought\nThinking Process:`** —
  утечка thinking-канала, хотя `config.json` пишет `thinking: false`. Причина не
  исследована.
- В остальных обрезанных строках — другой мусор: `3333…`, добивка неразрывными
  пробелами `\xa0` (в одной строке ответ целиком из них), HTML `<strong>`, обрывок JSON,
  развёрнутая проза вместо ответа.
- **Первый токен почти всегда служебный:** медиана `logprobs[0]` = −0.235, у 39.8 %
  строк `lp0 > −0.1` (вероятность > 0.90). У Qwen — 1.3 %. Поэтому сырая вероятность
  `exp(lp0)` для Gemma калибрована катастрофически (ECE 0.518), хотя ранжирует она
  всё же лучше случайного.

### 14.3. Разметка

| правило | единиц / 5975 | доля |
|---|---|---|
| strict | 1211 | 0.203 |
| relaxed | 1232 | 0.206 |
| filtered_a | 1074 | 0.180 |
| **filtered_b (итоговое)** | **1087** | **0.182** |

Сплиты: train 677/3588 = 0.189, val 215/1193 = 0.180, test 195/1194 = 0.163.
Фильтр `a` меняет 137 меток, `b` — 124, между собой они расходятся на 13 строках.
Общая доля правильных у Gemma выше, чем у Qwen (0.182 против 0.143).

### 14.4. Базовые сигналы Gemma

| признак | split | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---|---|
| logprob | val | 0.689 | 0.377 | — | — |
| logprob | test | 0.705 | 0.360 | — | — |
| entropy | val | 0.699 | 0.384 | — | — |
| entropy | test | 0.712 | 0.367 | — | — |
| logprob, калибр. | test | 0.705 | 0.360 | 0.131 | 0.018 |
| entropy, калибр. | test | 0.712 | 0.367 | 0.130 | 0.017 |
| сырая `exp(lp0)` | test | 0.705 | 0.360 | 0.464 | 0.540 |

Baseline у Gemma слабее, чем у Qwen (test AUROC 0.705–0.712 против 0.739–0.767), а
сырая вероятность бесполезна совсем.

### 14.5. Проба Gemma

Сетка `λ` та же: средние val AUROC 100 → 0.8193, 300 → 0.8343, **1000 → 0.8420**,
3000 → 0.8409. Выбрано `λ = 1000`, **точка C, слой 19**.

**Кривая val AUROC по слоям (λ = 1000):**

| слой | A | C |
|---|---|---|
| 0 | 0.739 | 0.778 |
| 1 | 0.767 | 0.800 |
| 2 | 0.771 | 0.799 |
| 3 | 0.773 | 0.816 |
| 4 | 0.780 | 0.835 |
| 5 | 0.782 | 0.848 |
| 6 | 0.781 | 0.858 |
| 7 | 0.791 | 0.862 |
| 8 | 0.792 | 0.878 |
| 9 | 0.785 | 0.889 |
| 10 | 0.796 | 0.900 |
| 11 | 0.806 | 0.898 |
| 12 | 0.802 | 0.900 |
| 13 | 0.799 | 0.900 |
| 14 | 0.801 | 0.907 |
| 15 | 0.807 | 0.898 |
| 16 | 0.812 | 0.898 |
| 17 | 0.818 | 0.897 |
| 18 | 0.827 | 0.900 |
| **19** | 0.826 | **0.908** |
| 20 | 0.829 | 0.905 |
| 21 | 0.823 | 0.903 |
| 22 | 0.823 | 0.903 |
| 23 | 0.828 | 0.903 |
| 24 | 0.825 | 0.898 |
| 25 | 0.830 | 0.887 |
| 26 | 0.836 | 0.880 |
| 27 | 0.836 | 0.878 |
| 28 | 0.833 | 0.877 |
| 29 | 0.827 | 0.874 |
| 30 | 0.828 | 0.872 |
| 31 | 0.830 | 0.873 |
| 32 | 0.838 | 0.871 |
| **33** | **0.840** | 0.876 |
| 34 | 0.828 | 0.870 |

| Выборка | AUROC [95 % ДИ] | AUPRC [95 % ДИ] | Оценка Брайера | ECE |
|---|---|---|---|---|
| val | 0.908 [0.886, 0.928] | 0.709 | 0.088 | 0.023 |
| **test** | **0.935 [0.918, 0.950]** | **0.744 [0.681, 0.804]** | **0.073** | **0.029** |

Platt-калибровка не меняет ничего (Brier 0.0735, ECE 0.0294).

Контроли: перемешанные метки — test AUROC 0.521 ± 0.056; слой 0 — A 0.714, C 0.780.

Отличие от Qwen: у Gemma тест **выше** val (0.935 против 0.908), тогда как у Qwen
тест ниже (0.857 против 0.890). Причина не установлена; val и test — разные наборы
вопросов (доля правильных 0.180 против 0.163), и на Gemma разброс между сплитами
оказался в другую сторону.

### 14.6. Сравнение Qwen и Gemma

| | Qwen3.5-0.8B | Gemma 4 E2B |
|---|---|---|
| слоёв × D | 24 × 1024 | 35 × 1536 |
| правильных (итог, filtered_b) | 0.143 | 0.182 |
| Базовый logprob, тестовый AUROC | 0.739 | 0.705 |
| Базовая энтропия, тестовый AUROC | 0.767 | 0.712 |
| проба: λ | 1000 | 1000 |
| проба: точка, слой | C, 13 | C, 19 |
| проба: val AUROC | 0.890 | 0.908 |
| **проба: test AUROC** | **0.857** [0.825, 0.885] | **0.935** [0.918, 0.950] |
| проба: test AUPRC | 0.593 | 0.744 |
| control: слой 0 (C), test | 0.718 | 0.780 |
| control: перемешанные метки | 0.490 ± 0.052 | 0.521 ± 0.056 |

Относительная глубина лучшего слоя почти совпала: 13/24 = 0.54 у Qwen и 19/35 = 0.54
у Gemma, точка C лучше A у обеих.

**Парное сравнение на одних и тех же вопросах** (`compare_probes.py`, bootstrap 1000,
ресэмплинг вопросов; у каждой модели свои метки, поэтому метки расходятся на 180 из
1189 строк):

| | значение | 95 % CI |
|---|---|---|
| общих тестовых строк | 1189 (Qwen 0.149, Gemma 0.164 положительных) | — |
| AUROC Qwen / Gemma | 0.858 / 0.936 | — |
| ΔAUROC (Gemma − Qwen) | **+0.078** | [+0.048, +0.106] |
| ΔAUPRC (Gemma − Qwen) | **+0.151** | [+0.080, +0.225] |

Все 1000 bootstrap-ресэмплов дали преимущество Gemma. Но это **не чистое сравнение
моделей**: метка у каждой модели своя (правильность её собственного ответа), и доля
правильных у Gemma выше (0.182 против 0.143). Разница отражает и то, что Gemma чаще
отвечает верно, и то, что её состояния лучше отделяют верное от неверного.

Пересечение меток на 5952 общих строках: обе верны 479, только Qwen 373, только
Gemma 606, обе неверны 4494.

**Артефакты.**

```
llama-hidden-states.exe -m gemma-4-E2B-it-Q4_K_M.gguf --batch data\main.jsonl \
  --generate --max-new-tokens 64 --max-len 1024 --layers all -ngl 99 --out out\main_gemma4e2b

python label.py --meta out\main_gemma4e2b\meta.jsonl --out out\main_gemma4e2b\labels.csv
python baseline.py --meta out\main_gemma4e2b\meta.jsonl --labels out\main_gemma4e2b\labels.csv \
  --out out\main_gemma4e2b\baseline.json --scores-out out\main_gemma4e2b\baseline_scores.csv
python probe.py --hidden-a out\main_gemma4e2b\hidden_a.npy --hidden-c out\main_gemma4e2b\hidden_c.npy \
  --meta out\main_gemma4e2b\meta.jsonl --labels out\main_gemma4e2b\labels.csv \
  --out out\main_gemma4e2b\probe.json --curve-out out\main_gemma4e2b\probe_curve.csv \
  --scores-out out\main_gemma4e2b\probe_scores.csv
python compare_probes.py --a out\main_qwen08\probe_scores.csv \
  --b out\main_gemma4e2b\probe_scores.csv --split test \
  --out out\compare_qwen08_gemma4e2b_test.json
```

## 15. Третья модель: gpt-oss-20b (шаг 8)

Модель: `gpt-oss-20b-MXFP4.gguf` (12.1 ГБ, архитектура `gpt-oss` = `LLM_ARCH_OPENAI_MOE`,
**24 слоя**, **D = 2880**, MoE с 32 экспертами, квантование MXFP4). Данные и сплиты те
же: `data/main.jsonl` (6000), пилот — первые 50 строк того же входа.

### 15.1. Режим: harmony-промпт с предзаполненным каналом `final`

Штатные способы отключить reasoning у gpt-oss в инструменте не работают:

- `--no-thinking` шаблон gpt-oss игнорирует — в промпте всё равно `Reasoning: medium`;
- `--reasoning on|off` и `--reasoning-budget` действуют через сэмплер, а генерация в
  инструменте — сырой greedy-argmax без сэмплера (`hidden-states.cpp:846-884`);
- `--chat-template-kwargs` инструмент не передаёт.

Обход без правок кода — предзаполнить канал `final`. В JSONL заменяется только
`question` (остальные ключи строки сохраняются), запуск идёт с `--no-template`:

```
<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.
Knowledge cutoff: 2024-06
Current date: 2026-10-21

Reasoning: medium

# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|><вопрос>
Answer with just the answer, no explanation.<|end|><|start|>assistant<|channel|>final<|message|>
```

Вход собирает `pipeline/make_gptoss_prompt.py` (проверен: побайтово воспроизводит
использованный файл `gptoss20b_final6000_q_v2.jsonl`; инструкция в промпте ровно одна —
это же проверяется в скрипте).

Точка A при таком промпте — последний токен нашего сообщения (`<|message|>` канала
`final`), а не `<|start|>assistant`. Это осознанное отклонение: без него 64 токена
уходят в канал `analysis` и всё обрезается (0/8 при 64 токенах, 4/8 при 128).

### 15.2. Пилот и полный прогон

Флаги: `--generate --max-new-tokens 64 --max-len 1024 --layers all --no-thinking
--no-template -ngl 11 --batch-rows 8`.

| Что | Пилот 50 | Полный (`out/main_gptoss20b_v2`) |
|---|---|---|
| примеров | 50 | 6000 |
| ok / skipped | 50 / 0 | 6000 / 0 |
| `truncated` | 0 | **27 (0.45 %)** |
| время | 46.1 s | **10733.5 s** |
| скорость | 1.08 ex/s | **0.56 ex/s** |
| retokenize mismatch | 0/50 | 21/6000 (0.3 %) |
| массивы | `[50, 24, 2880]` | `[6000, 24, 2880]`, по 829.4 МБ |
| `n_tokens` min/med/max | — | 87 / 101 / 210 |

Скорость полного прогона **не показатель батчинга**: первые ~2100 строк шли на
1.06 ex/s (столько же, сколько пилот), затем темп упал до 0.4–0.6 ex/s. Причина —
память машины, а не вход: свободной RAM оставалось 0.7–1 ГБ при 16 ГБ всего (процесс
занимает ~12 ГБ, из них 11 слоёв ≈ 4.6 ГБ на GPU), GPU при этом 99 %, 41–44 Вт, 53 °C,
без троттлинга. Тот же набор в первом прогоне (с дефектным входом, §15.2.1) прошёл за
5596 s (1.07 ex/s) — там память ещё не была зажата.

Пустых ответов и пустых `logprobs` нет; дубль `id` `bb_956` в `main.jsonl` (две разные
формулировки вопроса) обработан дважды, как и в прогонах Qwen/Gemma.

#### 15.2.1. Первый прогон и почему он не пошёл в отчёты

Первый полный прогон (6000/6000, 5596 s, 1.07 ex/s, `truncated` 23, strict 0.501)
сделан на входе, где инструкция `Answer with just the answer, no explanation.` стояла
в промпте **дважды**: она уже есть в `question` из `main.jsonl` (`prepare_data.py` её
добавляет), а сборщик harmony-промпта добавил ещё раз. Промпт не совпадал с пилотом,
поэтому числа промаркированы как недействительные. Результат сохранён в
`out/main_gptoss20b_dupinstr` (в отчёты не входит), а прогон повторён на исправленном
входе. Для справки: качество от этого почти не изменилось (strict 0.501 против 0.494,
проба C/16 test AUROC 0.919 против 0.925), но формально это другой промпт.

### 15.3. Разметка

| правило | единиц / 5973 | доля |
|---|---|---|
| strict | 2948 | 0.494 |
| relaxed | 2973 | 0.498 |
| filtered_a | 2910 | 0.487 |
| **filtered_b (итоговое)** | **2928** | **0.490** |

Сплиты (strict): train 1795/3588 = 0.500, val 569/1193 = 0.477, test 584/1192 = 0.490.
Без метки 27 строк — ровно все `truncated`; пустых и вырожденных, как у Gemma, нет.
Фильтр `a` меняет 38 меток, `b` — 20; между собой расходятся на 18 строках.

Доля правильных у gpt-oss-20b в **2.7 раза выше**, чем у Qwen3.5-0.8B (0.143) и
Gemma 4 E2B (0.182): 20B-модель отвечает на TriviaQA заметно лучше. Метка у каждой
модели своя (правильность её собственного ответа), поэтому AUPRC между моделями
напрямую не сравнивать: при доле положительных 0.49 AUPRC высок по построению.

### 15.4. Базовые сигналы

| признак | split | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---|---|
| logprob | val | 0.835 | 0.829 | — | — |
| logprob | test | 0.828 | 0.828 | — | — |
| entropy | val | 0.850 | 0.844 | — | — |
| entropy | test | 0.841 | 0.841 | — | — |
| logprob, калибр. | test | 0.828 | 0.828 | 0.174 | 0.057 |
| entropy, калибр. | test | 0.841 | 0.841 | 0.165 | 0.055 |
| сырая `exp(lp0)` | test | 0.828 | 0.828 | 0.175 | 0.064 |

Baseline сильнее, чем у Qwen (0.739/0.767) и Gemma (0.705/0.712), но и доля правильных
втрое выше — сравнение AUROC между моделями с разной базовой долей ограничено.

### 15.5. Проба

Сетка `λ` та же: средние val AUROC 100 → 0.7852, 300 → 0.8005, 1000 → 0.8117,
**3000 → 0.8147**. Выбрано `λ = 3000`, **точка C, слой 16**.

| Выборка | AUROC [95 % ДИ] | AUPRC [95 % ДИ] | Оценка Брайера | ECE |
|---|---|---|---|---|
| val | 0.9157 [0.900, 0.930] | 0.9057 | 0.1177 | 0.0418 |
| **test** | **0.9248 [0.909, 0.939]** | **0.9197 [0.894, 0.937]** | **0.1109** | **0.0531** |

Platt-калибровка: test Brier 0.1087, ECE 0.0312.

**Кривая val AUROC по слоям (λ = 3000):**

| слой | A | C |
|---|---|---|
| 0 | 0.671 | 0.669 |
| 1 | 0.687 | 0.705 |
| 2 | 0.694 | 0.729 |
| 3 | 0.707 | 0.744 |
| 4 | 0.712 | 0.766 |
| 5 | 0.734 | 0.782 |
| 6 | 0.737 | 0.797 |
| 7 | 0.740 | 0.818 |
| 8 | 0.759 | 0.843 |
| 9 | 0.766 | 0.862 |
| 10 | 0.782 | 0.877 |
| 11 | 0.785 | 0.882 |
| 12 | 0.790 | 0.899 |
| 13 | 0.793 | 0.902 |
| 14 | 0.810 | 0.914 |
| 15 | 0.837 | 0.914 |
| **16** | 0.843 | **0.916** |
| 17 | 0.849 | 0.909 |
| 18 | 0.852 | 0.906 |
| 19 | 0.857 | 0.901 |
| 20 | 0.857 | 0.899 |
| 21 | 0.853 | 0.893 |
| 22 | 0.851 | 0.888 |
| 23 | 0.843 | 0.882 |

Контроли: перемешанные метки — test AUROC 0.494 ± 0.074; слой 0 — A 0.632, C 0.684.
Разрыв val→test +0.009 (тест чуть выше val, как у Gemma).

Отличие от двух малых моделей: лучший слой — 16 из 24 (**67 % глубины**) против ~54 %
у Qwen (13/24) и Gemma (19/35). Сетку `λ`, точки и слои под это не подгоняли.

### 15.6. Сравнение трёх моделей

| | Qwen3.5-0.8B | Gemma 4 E2B | gpt-oss-20b |
|---|---|---|---|
| слоёв × D | 24 × 1024 | 35 × 1536 | 24 × 2880 |
| правильных (filtered_b) | 0.143 | 0.182 | 0.490 |
| Базовый logprob, тестовый AUROC | 0.739 | 0.705 | 0.828 |
| Базовая энтропия, тестовый AUROC | 0.767 | 0.712 | 0.841 |
| проба: λ | 1000 | 1000 | 3000 |
| проба: точка, слой | C, 13 | C, 19 | C, 16 |
| проба: val AUROC | 0.890 | 0.908 | 0.9157 |
| **проба: test AUROC** | **0.857** [0.825, 0.885] | **0.935** [0.918, 0.950] | **0.9248** [0.909, 0.939] |
| проба: test AUPRC | 0.593 | 0.744 | 0.9197 (доля + 0.49) |
| контроль: слой 0 (C), test | 0.718 | 0.780 | 0.684 |
| контроль: перемешанные метки | 0.490 ± 0.052 | 0.521 ± 0.056 | 0.494 ± 0.074 |

Выводы:

- скрытые состояния gpt-oss отделяют верный ответ от неверного почти так же, как
  у Gemma 4 E2B (0.925 против 0.935), и лучше, чем у Qwen3.5-0.8B (0.857);
- у gpt-oss контроль «слой 0» ниже (0.684), чем у Gemma (0.780), то есть прирост от
  глубоких слоёв больше;
- AUPRC 0.92 у gpt-oss выше «потолочного» AUPRC малых моделей просто потому, что
  правильных ответов половина; сравнение AUPRC между моделями здесь неинформативно.

### 15.7. Батчирование строк: что дало

Замеры на 200 строках того же типа (`gptoss20b_final200_q.jsonl`, `-ngl 11`):

| режим | `--batch-rows 1` | 4 | 8 | ускорение b8 |
|---|---|---|---|---|
| только состояния | 229.5 s (0.87 ex/s) | 68.6 s | **43.7 s (4.58 ex/s)** | ×5.2 |
| состояния + генерация | 533 s (0.37 ex/s) | 235.2 s | **193.2 s (1.04 ex/s)** | ×2.8 |

На полном наборе: 5596 s в первом прогоне (1.07 ex/s) при оценке одиночного режима
~16 000 s (0.37 ex/s, 4.4 ч) — ускорение ×2.9. Во втором прогоне темп упал до 0.56 ex/s
из-за нехватки RAM (§15.2), а не из-за батчинга.

Корректность батчинга проверена отдельно (§7 и `AGENTS.md`): при `--batch-rows 1`
результат побайтово совпадает с прежним одиночным; при 8 ответы совпадают текстом в
170/200 случаев, но метки — в 200/200; состояния расходятся на 0.1–0.5 % (cos median
1.00000, min 0.9987); повторный прогон побайтово идентичен. На малых моделях (Qwen,
Gemma) батчинг тоже работает, но выигрыш ~×1.2 — они упираются в накладные расходы.

### 15.8. Артефакты

```
python make_gptoss_prompt.py --in data\main.jsonl --out ..\..\..\gptoss20b_final6000_q_v2.jsonl

llama-hidden-states.exe -m gpt-oss-20b-MXFP4.gguf \
  --batch gptoss20b_final6000_q_v2.jsonl \
  --generate --max-new-tokens 64 --max-len 1024 --layers all --no-thinking --no-template \
  -ngl 11 --batch-rows 8 --out out\main_gptoss20b_v2

python label.py --meta out\main_gptoss20b_v2\meta.jsonl --out out\main_gptoss20b_v2\labels.csv
python baseline.py --meta out\main_gptoss20b_v2\meta.jsonl --labels out\main_gptoss20b_v2\labels.csv \
  --out out\main_gptoss20b_v2\baseline.json --scores-out out\main_gptoss20b_v2\baseline_scores.csv
python probe.py --hidden-a out\main_gptoss20b_v2\hidden_a.npy --hidden-c out\main_gptoss20b_v2\hidden_c.npy \
  --meta out\main_gptoss20b_v2\meta.jsonl --labels out\main_gptoss20b_v2\labels.csv \
  --out out\main_gptoss20b_v2\probe.json --curve-out out\main_gptoss20b_v2\probe_curve.csv \
  --scores-out out\main_gptoss20b_v2\probe_scores.csv
```

Каталоги: `out/main_gptoss20b_v2/` (действительный прогон), `out/main_gptoss20b/`
(неполный: 325/6000, остановлен вручную, массивы предвыделены), `out/main_gptoss20b_dupinstr/`
(полный, но с дефектным промптом; в отчёты не входит).

---

## 16. Кросс-модельные скоры проб (шаг 9)

**Задача.** Проверить, переносится ли проба между моделями. Перенос весов невозможен:
D = 1024 (Qwen), 1536 (Gemma), 2880 (gpt-oss), а проба линейна по вектору состояния.
Проверен более слабый, но корректный вариант: скор одной модели против **метки другой**
на общих строках одного сплита (`pipeline/cross_probe_scores.py`). Метки у моделей свои
(правильность собственного ответа), поэтому «кросс» измеряет перенос сигнала уверенности,
а не направления в пространстве.

**Метод.** Строки `probe_scores.csv` (val+test) склеиваются по `row`; берутся только
строки, которые обе модели отдали в одном сплите и у которых есть непустая метка
`correct_filtered_b`. Родные AUROC пересчитываются на том же подмножестве. Интервалы —
bootstrap по строкам (1000, seed 42). Контроль: AUROC(метка источника, метка цели) —
сколько даёт одно знание исхода второй модели.

**Тест** (общие строки 1186–1189):

| источник скора → метка | родной AUROC источника | родной AUROC цели | кросс AUROC [95 % CI] | метка → метка | согласие меток |
|---|---|---|---|---|---|
| Qwen → Gemma | 0.858 | 0.936 | 0.771 [0.732, 0.807] | 0.722 | 0.849 |
| Gemma → Qwen | 0.936 | 0.858 | 0.753 [0.712, 0.792] | 0.705 | 0.849 |
| gpt-oss → Qwen | 0.925 | 0.857 | 0.801 [0.766, 0.836] | 0.735 | 0.633 |
| Qwen → gpt-oss | 0.857 | 0.925 | 0.679 [0.648, 0.709] | 0.620 | 0.633 |
| gpt-oss → Gemma | 0.925 | 0.935 | 0.832 [0.803, 0.863] | 0.742 | 0.644 |
| Gemma → gpt-oss | 0.935 | 0.925 | 0.690 [0.658, 0.719] | 0.633 | 0.644 |

**Val** (1186 строк) даёт ту же картину: Qwen→Gemma 0.756, Gemma→Qwen 0.779,
gpt-oss→Qwen 0.780, Qwen→gpt-oss 0.668, gpt-oss→Gemma 0.802, Gemma→gpt-oss 0.689;
родные AUROC 0.891/0.909 (Qwen/Gemma), 0.916/0.915 (gpt-oss с каждой из малых).

**Наблюдения.**

- Перенос частичный: кросс AUROC 0.68–0.83 против 0.86–0.94 у родных проб. До 0.5
  («совсем не переносится») не падает — общий сигнал есть.
- Заметная его часть — сложность вопроса: контроль «знать исход второй модели» даёт
  0.62–0.74, согласие меток 63–85 %; кросс-скор выше контроля во всех направлениях
  (+0.03…+0.09).
- Асимметрия связана с базовыми долями: 0.49 правильных у gpt-oss против 0.15–0.16
  у малых; редкое событие («малая модель права») труднее ранжировать.
- Корреляция скоров 0.44–0.50. AUPRC между парами не сравнивается (разные доли).
- Стратификация (§16.1) показывает, что часть сигнала остаётся и при фиксированном
  исходе источника, то есть это не только общая бинарная правильность.

**Артефакты:** `out/cross_qwen08_gemma4e2b_{test,val}.json`,
`out/cross_qwen08_gptoss20b_v2_{test,val}.json`,
`out/cross_gemma4e2b_gptoss20b_v2_{test,val}.json`; скрипт
`pipeline/cross_probe_scores.py`.

### 16.1 Стратификация по метке источника

Чтобы отделить «известно, права ли A» от сигнала в самом скоре, строки делятся по метке
A, и AUROC(скор A, метка B) считается внутри каждой страты (`cross_probe_strata.py`).
Дополнительно логистика «метка A → метка B» сравнивается с «метка A + скор A»; обучение
на одном сплите, проверка на другом.

| направление | overall | внутри A верно | внутри A неверно | метка A → +скор A |
|---|---|---|---|---|
| Qwen → Gemma | 0.771 | 0.712 [0.633, 0.786] | 0.675 [0.617, 0.735] | 0.705 → 0.794 (+0.089) |
| Gemma → Qwen | 0.753 | 0.587 [0.512, 0.672] | 0.614 [0.549, 0.676] | 0.722 → 0.773 (+0.051) |
| gpt-oss → Qwen | 0.801 | 0.689 [0.637, 0.737] | 0.622 [0.490, 0.745] | 0.735 → 0.811 (+0.076) |
| Qwen → gpt-oss | 0.679 | 0.821 [0.742, 0.896] | 0.599 [0.564, 0.636] | 0.620 → 0.692 (+0.072) |
| gpt-oss → Gemma | 0.832 | 0.730 [0.685, 0.773] | 0.671 [0.550, 0.789] | 0.742 → 0.836 (+0.095) |
| Gemma → gpt-oss | 0.690 | 0.747 [0.633, 0.851] | 0.590 [0.555, 0.626] | 0.633 → 0.697 (+0.064) |

Тест, логистика обучена на val; на val (обучение на test) внутри страт 0.607–0.679,
добавка скора +0.061…+0.103.

**Вывод.** Даже при фиксированном исходе A скор остаётся информативным: 0.59–0.82
внутри страт (в основном 0.60–0.73), добавка к логистике +0.05…+0.10. Значит,
выше-случайный кросс — не только «общая бинарная правильность»: скор несёт
градуированную информацию о трудности вопроса. Оговорки: страты с редким классом
(gpt-oss ошибся, малая модель права: 21–22 положительных) дают широкие интервалы;
переносом весов это по-прежнему не является, и отдельного контроля на длину
вопроса/logprob не делалось.

**Артефакты:** `out/cross_strata_<a>_<b>_{test,val}.json` (12 файлов); скрипт
`pipeline/cross_probe_strata.py`.

---

## 17. Четвёртая модель: Nemotron 3 Nano 4B (шаг 10)

Модель: `NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf`, архитектура `nemotron_h` — **гибрид**:
42 слоя, **D = 3136**, чередование Mamba/SSM и attention блоков. Данные и сплиты те же:
`data/main.jsonl` (6000), пилот — `data/pilot.jsonl` (200).

### 17.1. Особенность архитектуры: `l_out` есть только на 17 слоях из 42

У `nemotron_h` скрытое состояние `l_out` эмитится только в `build_ffn_layer`
(`src/models/nemotron-h.cpp:255`). SSM/attention слои отдают наружу лишь
`nemotron_h_block_out`, поэтому `l_out` существует ровно на 17 слоях:

```
1, 3, 5, 8, 10, 13, 15, 18, 20, 22, 25, 27, 29, 33, 37, 39, 41
```

Прежняя версия инструмента требовала захвата **всех** выбранных слоёв
(`st.n_cap_c != L_sel` → `skipped`). При `--layers all` выбиралось 42 слоя,
захватывалось 17, и каждая строка получала `status: skipped`, а массивы оставались
нулевыми (файлы при этом заранее размечены под полный размер, поэтому «выглядели
правильными»). Так были потеряны прогон `out/main_nemotron3nano4b` (5266 строк, 2.7 ч)
и пилот `out/pilot_nemotron3nano4b` (там же повторный запуск в тот же каталог перезаписал
`config.json`). Оба каталога помечены `README-invalid.md` и в анализ не входят.

Что исправлено в инструменте (коммит вместе с этим разделом):

- перед прогоном делается один пробный decode на BOS, собираются реально существующие
  `l_out-N`, и выбранные слои без `l_out` выбрасываются с предупреждением в лог;
  исходный список сохраняется в `config.json` как `layers_requested`;
- `write_skipped` больше не затирает сгенерированный ответ (`generated`, `truncated`,
  `n_tokens`, `pos_a`, `pos_c`, `logprobs`, `entropies` пишутся как есть);
- при неполном захвате в лог пишется, каких именно слоёв не хватило.

Побочно: прежние «результаты» Nemotron (AUROC 0.500, accuracy 1.000) были получены
скриптами-обходами на нулевых массивах и удалены; для проверки каталога добавлен
`pipeline/verify_run.py`.

### 17.2. Прогон

Флаги: `--generate --max-new-tokens 64 --max-len 1024 --layers all -ngl 99`
(batch-rows 1, `--out out/main_nemotron3nano4b_v2`).

| Что | Пилот 200 | Полный (`out/main_nemotron3nano4b_v2`) |
|---|---|---|
| примеров | 200 | 6000 |
| ok / skipped | 200 / 0 | **6000 / 0** |
| `truncated` | 0 | **5 (0.08 %)** |
| время | 44.7 s | **1320.6 s** (22 мин) |
| скорость | 4.48 ex/s | **4.54 ex/s** |
| retokenize mismatch | 0/200 | 19/6000 (0.3 %) |
| массивы | `[200, 17, 3136]` | `[6000, 17, 3136]`, по 610 МБ |
| слоёв в `config.json` | 17 (`layers_requested` 42) | 17 (`layers_requested` 42) |

По времени это самый медленный из трёх прогонов малых моделей, но разрыв мал:
1320.6 s против 1258.1 s у Gemma 4 E2B (4.77 ex/s) и 1287.1 s у Qwen3.5-0.8B
(4.66 ex/s) — 3–5 %. То есть 17 слоёв вместо 24–35 и короткие ответы (медиана 3 токена)
не дают выигрыша: прогон упирается не в число захватываемых слоёв, а в сам проход по
42-слойной сети на каждый токен. gpt-oss для сравнения — 10733.5 s. Батчинг здесь не
помогает: на 50 строках `--batch-rows 1` и `4` дают одинаковые 10.4 с (доминирует
генерация), поэтому полный прогон сделан с `batch-rows 1`.

Ответы короткие: медиана 3 токена, среднее 3.6, максимум 64 (все 5 `truncated`).
Пустых ответов нет, вырожденных (`}`, `?`, `<|channel>thought`, как у Gemma) тоже нет.
Дубль `id` `bb_956` из `main.jsonl` обработан дважды, как и в остальных прогонах.
`verify_run.py --full` по каталогу: 0 failed (единственное предупреждение — про
выброшенные 25 слоёв без `l_out`).

### 17.3. Разметка

| правило | единиц / 5995 | доля |
|---|---|---|
| strict | 1767 | 0.295 |
| relaxed | 1777 | 0.296 |
| filtered_a | 1693 | 0.282 |
| **filtered_b (итоговое)** | **1708** | **0.285** |

Сплиты (strict): train 1097/3598 = 0.305, val 327/1197 = 0.273, test 343/1200 = 0.286.
Без метки 5 строк — ровно все `truncated`. Strict и relaxed расходятся на 10 строках
(relaxed добавляет 10, ни одной не убирает). Фильтр `a` снимает 74 верных ответа, у
которых совпавшая фраза встречается в самом вопросе; фильтр `b` — 59 из них (у 15 фраза
совпадает с эталоном `gold_main`, и такой ответ не снимается).

Доля правильных 0.285 — между малыми моделями (Qwen 0.143, Gemma 0.182) и gpt-oss (0.490):
4B-модель отвечает на TriviaQA точнее 0.8B/2B, но заметно хуже 20B. Метка у каждой модели
своя (правильность её собственного ответа), поэтому AUPRC между моделями несопоставим:
при доле положительных 0.285 он ниже по построению, чем при 0.49.

### 17.4. Базовые сигналы

| признак | split | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---|---|
| logprob | val | 0.783 | 0.578 | — | — |
| logprob | test | 0.802 | 0.613 | — | — |
| entropy | val | 0.806 | 0.608 | — | — |
| entropy | test | 0.816 | 0.635 | — | — |
| logprob, калибр. | test | 0.802 | 0.613 | 0.153 | 0.034 |
| entropy, калибр. | test | 0.816 | 0.635 | 0.146 | 0.020 |
| сырая `exp(lp0)` | test | 0.802 | 0.613 | 0.170 | 0.124 |

Baseline сильнее, чем у Qwen (0.739/0.767) и Gemma (0.705/0.712), но слабее gpt-oss
(0.828/0.841) — как и доля правильных. Сырая вероятность первого токена плохо
калибрована (ECE 0.124), калибровка на val это исправляет (0.020–0.034); ранжирование
(ECE) от монотонного преобразования не зависит.

### 17.5. Проба

Сетка `λ` та же: средние val AUROC 100 → 0.7898, 300 → 0.8053, 1000 → 0.8155,
**3000 → 0.8177**. Выбрано `λ = 3000`, **точка C, слой 20** (8-й индекс в списке
17 доступных слоёв).

| Выборка | AUROC [95 % ДИ] | AUPRC [95 % ДИ] | Оценка Брайера | ECE |
|---|---|---|---|---|
| val | 0.9059 [0.887, 0.924] | 0.7930 [0.750, 0.832] | 0.1052 | 0.0469 |
| **test** | **0.8819 [0.860, 0.901]** | **0.7357 [0.685, 0.782]** | **0.1198** | **0.0412** |

Platt-калибровка почти не меняет: test Brier 0.1199, ECE 0.0392.

**Кривая val AUROC по слоям (λ = 3000):**

| слой | A | C |
|---|---|---|
| 1 | 0.681 | 0.709 |
| 3 | 0.704 | 0.748 |
| 5 | 0.745 | 0.772 |
| 8 | 0.740 | 0.803 |
| 10 | 0.767 | 0.825 |
| 13 | 0.777 | 0.851 |
| 15 | 0.788 | 0.881 |
| 18 | 0.803 | 0.896 |
| **20** | 0.833 | **0.906** |
| 22 | 0.835 | 0.903 |
| 25 | 0.845 | 0.900 |
| 27 | 0.838 | 0.874 |
| 29 | 0.828 | 0.857 |
| 33 | 0.811 | 0.850 |
| 37 | 0.799 | 0.830 |
| 39 | 0.838 | 0.852 |
| 41 | 0.852 | 0.860 |

Плато 18–25 (0.896–0.906) — то же поведение, что у остальных моделей: сигнал растёт до
середины сети и выходит на плато, затем медленно падает. Точка C выше A везде; максимум
различия — на слоях 15–18 (0.09), на первых слоях 1–5 оно 0.03–0.04, а на последних
(33–41) падает до 0.01–0.04, то есть к концу сети A и C сближаются.

Контроли: перемешанные метки — test AUROC 0.481 ± 0.035 (5 перестановок); слой 0 —
A 0.649, C 0.650 на тесте. Разрыв val→test **−0.024** (тест ниже val), в пределах
обычного 0.04; обратной аномалии, как у Gemma (+0.027), нет.

Лучший слой — 20 из 42 (**49 % глубины**), чуть мельче, чем у Qwen (13/24 = 57 %),
Gemma (19/35 = 56 %) и gpt-oss (16/24 = 70 %). Сетку `λ`, точки и слои под это не
подгоняли: выбранные слои ограничены архитектурой (17 из 42), и все 17 пройдены одним
проходом по сетке.

### 17.6. Сравнение четырёх моделей

| | Qwen3.5-0.8B | Gemma 4 E2B | gpt-oss-20b | Nemotron 3 Nano 4B |
|---|---|---|---|---|
| слоёв × D | 24 × 1024 | 35 × 1536 | 24 × 2880 | 42 × 3136 (17 с `l_out`) |
| правильных (filtered_b) | 0.143 | 0.182 | 0.490 | 0.285 |
| Базовый logprob, тестовый AUROC | 0.739 | 0.705 | 0.828 | 0.802 |
| Базовая энтропия, тестовый AUROC | 0.767 | 0.712 | 0.841 | 0.816 |
| проба: λ | 1000 | 1000 | 3000 | 3000 |
| проба: точка, слой | C, 13 | C, 19 | C, 16 | C, 20 |
| проба: глубина слоя | 57 % | 56 % | 70 % | 49 % |
| проба: val AUROC | 0.890 | 0.908 | 0.9157 | 0.9059 |
| **проба: test AUROC** | **0.857** [0.825, 0.885] | **0.935** [0.918, 0.950] | **0.9248** [0.909, 0.939] | **0.8819** [0.860, 0.901] |
| проба: test AUPRC | 0.593 | 0.744 | 0.9197 | 0.7357 |
| контроль: слой 0 (C), test | 0.718 | 0.780 | 0.684 | 0.650 |
| контроль: перемешанные метки | 0.490 ± 0.052 | 0.521 ± 0.056 | 0.494 ± 0.074 | 0.481 ± 0.035 |

Парные bootstrap-сравнения на тесте (`compare_probes.py`, ресэмплинг по вопросам, у
каждой модели своя метка):

| пара | ΔAUROC [95 % CI] | ΔAUPRC [95 % CI] | доля выборок, где Nemotron выше |
|---|---|---|---|
| Nemotron vs Qwen | **+0.0255** [−0.005, +0.060] | **+0.148** [+0.079, +0.218] | 0.949 |
| Nemotron vs Gemma | **−0.0536** [−0.079, −0.028] | −0.009 [−0.079, +0.056] | 0.000 |
| Nemotron vs gpt-oss | **−0.0427** [−0.067, −0.021] | −0.183 [−0.230, −0.138] | 0.000 |

Выводы:

- Nemotron 4B по пробам **лучше Qwen3.5-0.8B** (+0.026 AUROC, AUPRC +0.15 из-за вдвое
  большей доли правильных; интервал ΔAUROC чуть задевает ноль), **хуже Gemma 4 E2B**
  (−0.054, значимо) и **хуже gpt-oss-20b** (−0.043 по AUROC и −0.18 по AUPRC).
- По AUPRC с Gemma разницы нет (−0.009, интервал широкий) — но AUPRC у моделей с разной
  базовой долей (0.285 против 0.182) сравнивать нельзя; это совпадение, а не «равенство».
- Разрыв «проба минус baseline» у Nemotron самый маленький из четырёх:
  0.8819 против 0.802 (logprob), то есть **+0.08 AUROC** сверх первого токена; у Qwen
  +0.12, у gpt-oss +0.10, у Gemma +0.23. Причина не исследовалась; вероятная — у 4B
  первый токен уже неплохо ранжирует вопросы (baseline 0.802).
- Контроль «слой 0» у Nemotron самый низкий (0.650), значит прирост от глубоких слоёв
  относительно начала сети больше, чем у остальных: 0.65 → 0.88.

### 17.7. Кросс-модельные скоры с участием Nemotron

Тот же метод, что в §16 (`cross_probe_scores.py`): скор одной модели против метки
другой на общих строках теста. Здесь `b` — Nemotron.

| направление | родной AUROC источника | родной AUROC цели | кросс AUROC [95 % CI] | метка → метка | согласие меток |
|---|---|---|---|---|---|
| Nemotron → Qwen | 0.883 | 0.857 | 0.794 [0.755, 0.829] | 0.775 | 0.799 |
| Qwen → Nemotron | 0.857 | 0.883 | 0.732 [0.697, 0.766] | 0.676 | 0.799 |
| Nemotron → Gemma | 0.881 | 0.935 | 0.812 [0.776, 0.843] | 0.763 | 0.797 |
| Gemma → Nemotron | 0.935 | 0.881 | 0.725 [0.690, 0.758] | 0.682 | 0.797 |
| Nemotron → gpt-oss | 0.882 | 0.925 | 0.744 [0.715, 0.773] | 0.711 | 0.719 |
| gpt-oss → Nemotron | 0.925 | 0.882 | 0.815 [0.786, 0.841] | 0.766 | 0.719 |

Картина как в §16: перенос частичный (0.72–0.82 против родных 0.86–0.94), везде выше
контроля «знать исход второй модели» на +0.02…+0.06, корреляция скоров 0.52–0.58
(у Nemotron с Gemma 0.52, с gpt-oss 0.58 — самая высокая из всех пар). Асимметрия
прежняя и объясняется базовыми долями: скор Nemotron (доля 0.285) хорошо ранжирует
метки моделей с редким событием и хуже — метку gpt-oss (0.49).

### 17.8. Артефакты

```
llama-hidden-states.exe -m NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf \
  --batch data\main.jsonl --generate --max-new-tokens 64 --max-len 1024 \
  --layers all -ngl 99 --out out\main_nemotron3nano4b_v2

python label.py --meta out\main_nemotron3nano4b_v2\meta.jsonl --out out\main_nemotron3nano4b_v2\labels.csv
python verify_run.py --dir out\main_nemotron3nano4b_v2 --full
python baseline.py --meta out\main_nemotron3nano4b_v2\meta.jsonl --labels out\main_nemotron3nano4b_v2\labels.csv \
  --out out\main_nemotron3nano4b_v2\baseline.json --scores-out out\main_nemotron3nano4b_v2\baseline_scores.csv
python probe.py --hidden-a out\main_nemotron3nano4b_v2\hidden_a.npy --hidden-c out\main_nemotron3nano4b_v2\hidden_c.npy \
  --meta out\main_nemotron3nano4b_v2\meta.jsonl --labels out\main_nemotron3nano4b_v2\labels.csv \
  --out out\main_nemotron3nano4b_v2\probe.json --curve-out out\main_nemotron3nano4b_v2\probe_curve.csv \
  --scores-out out\main_nemotron3nano4b_v2\probe_scores.csv
```

Каталоги: `out/main_nemotron3nano4b_v2/` — действительный прогон (6000 строк, 17 слоёв,
`verify.json` внутри); `out/main_nemotron3nano4b/` и `out/pilot_nemotron3nano4b/` —
непригодны (`README-invalid.md`), оставлены как свидетельство ошибки.
Кросс-скоры: `out/cross_{qwen08,gemma4e2b,gptoss20b_v2}_nemotron_{test,val}.json`
(6 файлов). Веса пробы: `probe_model.npz`.

## 18. Эффект кванта: Qwen3.5-0.8B BF16 vs Q4_K_M (шаг 11)

Серия сравнений размеров Qwen 3.5 будет собрана на весах **Q4_K_M от unsloth** (BF16
для 4B+ не влезает в 6 ГБ VRAM). Поэтому нужен якорь: тот же инструмент, тот же вход и
тот же протокол пробы на модели, у которой есть и BF16-, и Q4-прогон. Такой моделью
взят Qwen3.5-0.8B: BF16-эталон — §11–§13 (`out/main_qwen08`), рядом сделан полный
прогон Q4_K_M (`out/main_qwen08_q4`, 532 517 120 байт, unsloth).

Пилот 200 строк до полного прогона вёлся отдельно (`out/pilot_qwen08_q4`,
`out/pilot_qwen08_iq2`). IQ2_XXS как кандидат отброшен: 196/200 `truncated`, генерация
уходит в `<think>` и обрывается на 64 токенах — метки непригодны, в сравнения не идёт.

### 18.1. Прогон

```
llama-hidden-states.exe -m Qwen3.5-0.8B-Q4_K_M.gguf \
  --batch data\main.jsonl --generate --max-new-tokens 64 --max-len 1024 \
  --layers all -ngl 99 --out out\main_qwen08_q4
```

| | BF16 (`main_qwen08`) | Q4_K_M (`main_qwen08_q4`) |
|---|---|---|
| итог | 6000/6000 ok, 0 skipped | 6000/6000 ok, 0 skipped |
| `truncated` | 23 | **22** |
| `retokenize mismatch` | 29/6000 (0.5 %) | 38/6000 (0.6 %) |
| время | 1287.1 s (4.66 ex/s) | **731.8 s (8.20 ex/s)** |
| массивы | `[6000, 24, 1024]` f16 | `[6000, 24, 1024]` f16 |
| `config.json` | template true, thinking false, 24 слоя | то же |

`verify_run.py --full` по Q4-каталогу: **0 failed, 0 warnings** (`verify.json`), дубль
`bb_956` распознан как дубль входного файла, NaN/Inf нет. Квант дал **×1.76 по
скорости** и ровно те же формы/слои — на подготовку данных и захват состояний
квантование не влияет.

### 18.2. Разметка

| | BF16 | Q4_K_M |
|---|---|---|
| strict | 0.168 (1004/5977) | 0.143 (854/5978) |
| relaxed | 0.172 (1027/5977) | 0.147 (881/5978) |
| `correct_filtered_a` | 0.142 | 0.117 |
| `correct_filtered_b` | 0.143 (856/5977) | **0.118** (707/5978) |
| null | 23 (все `truncated`) | 22 (все `truncated`) |
| strict ≠ relaxed | — | 27 строк |
| по сплитам (strict) | — | train 0.144, val 0.124, test 0.157 |

Q4 ниже по всем колонкам: strict 0.143 против 0.168, `correct_filtered_b` 0.118 против
0.143 (в test 150 положительных против 178). То есть Q4 чаще даёт и неверный, и
формально верный, но «пустой/вырожденный» ответ, который отсекает фильтр b. Строки не
удалялись: они получают пустую метку и не входят в оценку.

### 18.3. Базовые сигналы

| | Валидационный AUROC | Тестовый AUROC | Тестовый AUPRC | ECE (калибр.) |
|---|---|---|---|---|
| logprob | 0.724 | 0.680 [0.634, 0.722] | 0.241 | 0.031 |
| entropy | 0.742 | 0.717 [0.668, 0.758] | 0.270 | 0.026 |

Сырая `exp(lp0)` плохо калибрована (ECE 0.087 — первый токен почти всегда служебный),
после Platt-калибровки на val — 0.031/0.026. Для сравнения у BF16 test logprob 0.739,
entropy 0.767: Q4-прогон ранжирует чуть хуже, но AUPRC сравнивать нельзя — базовая доля
у него 0.125 против 0.149.

### 18.4. Проба

Протокол не менялся: сетка λ `{100, 300, 1000, 3000}`, точки A/C, все 24 слоя, выбор
пары (точка, слой) по max val AUROC, тест считается один раз.

Средний val AUROC по сетке λ: 0.7987 / 0.8119 / **0.8144** / 0.8053 → λ = 1000
(у BF16 тоже 1000).

| | BF16 | Q4_K_M |
|---|---|---|
| выбранная пара | C, слой 13 (57 % глубины) | **C, слой 13** |
| val AUROC / AUPRC | 0.8895 / 0.6345 | 0.8838 [0.850, 0.912] / 0.5787 |
| test AUROC | 0.8570 [0.8247, 0.8851] | **0.8709** [0.840, 0.900] |
| test AUPRC | 0.5931 | 0.5477 |
| test Brier / ECE | 0.0892 / 0.0189 | 0.0792 / 0.0227 |
| контроль: перемешанные метки | 0.490 ± 0.052 | 0.503 ± 0.064 |
| контроль: слой 0 (C), test | 0.718 | 0.716 |
| контроль: слой 0 (A), test | — | 0.684 |

Выбор (точка C, слой 13, λ = 1000) **совпал с BF16 полностью**, контроли в норме,
разрыв val→test отрицательный (−0.013), то есть тест не «подрос» — аномалий нет.

### 18.5. Сравнение с BF16 и перенос весов

Парный bootstrap по вопросам (`compare_probes.py`):

| сравнение | ΔAUROC [95 % CI] | ΔAUPRC [95 % CI] |
|---|---|---|
| test, BF16 → Q4 | **+0.0138** [−0.0125, +0.0441] | −0.0454 [−0.108, +0.017] |
| val, BF16 → Q4 | −0.0060 [−0.038, +0.0242] | −0.0559 [−0.129, +0.020] |

ΔAUROC в пределах нуля: квант качество пробы не меняет. ΔAUPRC отрицательный только
потому, что у Q4 ниже базовая доля (0.125 против 0.149 в test) — AUPRC между квантами
и между размерами сравнивать нельзя.

Перенос обученных весов (`apply_probe_model.py`, новый скрипт):

| направление | test AUROC | test AUPRC | val AUROC |
|---|---|---|---|
| BF16-проба → состояния Q4 | 0.8677 | 0.5595 | 0.8785 |
| Q4-проба → состояния BF16 | 0.8634 | 0.5838 | 0.8920 |
| родная проба Q4 | 0.8709 | 0.5477 | 0.8838 |

Перенос даёт то же качество, что и обучение заново (0.8677 против 0.8709): направление
разделяющей гиперплоскости между квантами устойчиво, пересчитывать `mu/sd` на новых
состояниях почти не требуется. Практический вывод для серии размеров: проба,
снятая на одном кванте, применима к другому без потери.

### 18.6. Что меняет квант: ответы, метки, состояния

- Ответы текстово совпадают у BF16 и Q4 лишь на **1897/6000 (31.6 %)** строк — при
  greedy-декодировании расхождение в один токен уводит всю реплику.
- Метка `correct_filtered_b` при этом совпадает на **5560/5961 (93.3 %)**: BF16 верно и
  Q4 неверно — 275 строк, наоборот — 126. У `correct_strict` согласие 93.0 %
  (283 против 132), то есть квант чаще ломает именно формально-верные ответы.
- Сдвиг представлений (`state_shift_bf16_vs_q4.json`, 5961 общая годная строка):
  - точка A (один и тот же промпт): cosine median **0.975**, min 0.937, относительный
    L2 median 0.225 — это чистый эффект квантования;
  - точка C на строках с **одинаковым ответом** (1897): cosine median **0.9859**,
    p05 0.9747, min 0.915, относительный L2 median 0.168;
  - точка C по всем строкам: cosine median 0.926 — разница почти целиком объясняется
    разными текстами ответов, а не порчей векторов.

Итог: квант сдвигает скрытые состояния (cosine 0.97–0.99), но не меняет ни выбранную
точку/слой/λ, ни (в пределах CI) качество пробы. Метки у двух квантов — разные
события (Q4 реже отвечает правильно), поэтому в серии размеров каждая модель
сравнивается по своим меткам, а перенос весов пробы между квантами допустим.

### 18.7. Артефакты

```
python label.py --meta out\main_qwen08_q4\meta.jsonl --out out\main_qwen08_q4\labels.csv
python verify_run.py --dir out\main_qwen08_q4 --full --json out\main_qwen08_q4\verify.json
python baseline.py --meta out\main_qwen08_q4\meta.jsonl --labels out\main_qwen08_q4\labels.csv \
  --out out\main_qwen08_q4\baseline.json --scores-out out\main_qwen08_q4\baseline_scores.csv
python probe.py --hidden-a out\main_qwen08_q4\hidden_a.npy --hidden-c out\main_qwen08_q4\hidden_c.npy \
  --meta out\main_qwen08_q4\meta.jsonl --labels out\main_qwen08_q4\labels.csv \
  --out out\main_qwen08_q4\probe.json --curve-out out\main_qwen08_q4\probe_curve.csv \
  --scores-out out\main_qwen08_q4\probe_scores.csv
python compare_probes.py --a out\main_qwen08\probe_scores.csv --b out\main_qwen08_q4\probe_scores.csv \
  --split test --out out\compare_qwen08_bf16_vs_q4_test.json
python apply_probe_model.py --model out\main_qwen08\probe_model.npz --dir out\main_qwen08_q4 \
  --split test --out out\main_qwen08_q4\probe_from_bf16_test.json
```

Каталог `out/main_qwen08_q4/`: `probe.json`, `probe_curve.csv`, `probe_scores.csv`,
`probe_model.npz`, `baseline.json`, `baseline_scores.csv`, `labels.csv`, `meta.jsonl`,
`config.json`, `verify.json`, `probe_from_bf16_{val,test}.json`,
`probe_from_q4_on_bf16_{val,test}.json`, `state_shift_bf16_vs_q4.json`.
Сравнения: `out/compare_qwen08_bf16_vs_q4_{test,val}.json`. Пилоты:
`out/pilot_qwen08_q4`, `out/pilot_qwen08_iq2` (IQ2 — только как свидетельство отказа
генерации).

## 19. Серия размеров Qwen 3.5: 0.8B, 2B, 4B в Q4_K_M (шаг 12)

Якорь кванта (§18) показал, что Q4_K_M не меняет ни выбор пробы, ни качество в пределах
CI, поэтому серия размеров идёт на Q4_K_M от unsloth: BF16 для 4B+ не влезает в 6 ГБ
VRAM. Прогнаны Qwen3.5-2B (24 слоя, D = 2048) и Qwen3.5-4B (32 слоя, D = 2560). Вход,
флаги и протокол пробы — те же, что у якоря; менялся только файл модели. 9B пока не
скачан.

### 19.1. Прогоны

| | 0.8B (`main_qwen08_q4`) | 2B (`main_qwen35_2b_q4`) | 4B (`main_qwen35_4b_q4`) |
|---|---|---|---|
| слоёв × D | 24 × 1024 | 24 × 2048 | 32 × 2560 |
| размер GGUF | 532 МБ | 1.19 ГБ | 2.55 ГБ |
| пилот 200 | — | 28.7 s, 6.96 ex/s, `truncated` 1 | 44.2 s, 4.53 ex/s, `truncated` 1 |
| итог | 6000/6000 ok, 0 skipped | 6000/6000 ok, 0 skipped | 6000/6000 ok, 0 skipped |
| `truncated` | 22 (0.4 %) | 32 (0.5 %) | 20 (0.3 %) |
| `retokenize mismatch` | 38 (0.6 %) | 23 (0.4 %) | 13 (0.2 %) |
| время | 731.8 s (8.20 ex/s) | 866.0 s (6.93 ex/s) | 1483.5 s (4.04 ex/s) |
| массивы | `[6000, 24, 1024]` | `[6000, 24, 2048]` | `[6000, 32, 2560]` |

Пилоты (`out/pilot_qwen35_2b_q4`, `out/pilot_qwen35_4b_q4`) дали 200/200 ok, по одному
`truncated`, `retokenize mismatch` 0/200 и ожидаемые формы — время полного прогона
предсказано ими верно (2B: 28.7 × 30 = 861 s против 866 s; 4B: 44.2 × 30 = 1326 s
против 1483.5 s). `verify_run.py --full` по обоим каталогам: **0 failed, 0 warnings**.

Оговорка по времени 4B: прогон шёл параллельно с CPU-пробой 2B, поэтому 4.04 ex/s —
оценка снизу (в пилоте 4.53 ex/s, в одиночном режиме ожидаемо примерно столько же).

### 19.2. Разметка

| | 0.8B Q4 | 2B Q4 | 4B Q4 |
|---|---|---|---|
| strict | 0.143 (854/5978) | 0.265 (1582/5967) | 0.456 (2727/5980) |
| relaxed | 0.147 (881) | 0.268 (1600) | 0.460 (2749) |
| `filtered_a` | 0.117 (700) | 0.251 (1495) | 0.451 (2695) |
| `filtered_b` | 0.118 (707) | 0.253 (1507) | 0.454 (2714) |
| null | 22 (все `truncated`) | 33 (32 `truncated` + 1 вырожденный) | 20 (все `truncated`) |
| strict по сплитам | 0.144 / 0.124 / 0.157 | 0.269 / 0.243 / 0.275 | 0.467 / 0.434 / 0.445 |

Доля правильных растёт с размером монотонно и сильно: 0.118 → 0.253 → 0.454 по
`filtered_b`. Пустых ответов нет ни у одной модели. У 2B нашёлся один вырожденный ответ
(`#`, `dpql_1540`, row 2083, 41 токен) — он получил пустую метку, строка не удалена;
у 4B вырожденных нет. `strict ≠ relaxed` у 2B на 18 строках, у 4B — на 22 (у 0.8B Q4 — 27).

Пилот дал ту же картину, что и полный прогон (2B: strict 0.246 на 199 строках, 4B:
0.457), — на большем наборе разметка не «поехала».

### 19.3. Базовые сигналы

| | 0.8B Q4 | 2B Q4 | 4B Q4 |
|---|---|---|---|
| logprob, val | 0.724 | 0.779 | 0.866 |
| logprob, test | 0.680 [0.634, 0.722] | 0.783 [0.754, 0.813] | 0.870 [0.848, 0.890] |
| entropy, test | 0.717 [0.668, 0.758] | 0.794 [0.765, 0.822] | 0.878 [0.856, 0.897] |
| test AUPRC (logprob / entropy) | 0.241 / 0.270 | 0.583 / 0.584 | 0.842 / 0.848 |
| ECE после калибровки | 0.031 / 0.026 | 0.034 / 0.028 | 0.060 / 0.033 |
| сырая `exp(lp0)`, ECE | 0.087 | 0.087 | 0.054 |

Сырая вероятность первого токена плохо калибрована у всех (ECE 0.054–0.087: первый токен
почти всегда служебный), после Platt на val — 0.03–0.06. Главное — насколько baseline
информативен: 0.680 → 0.783 → 0.870 по logprob. Это и определяет, много ли добавляет
проба (§19.6).

### 19.4. Проба

Протокол не менялся: сетка λ `{100, 300, 1000, 3000}`, точки A/C, все слои, пара
(точка, слой) по max val AUROC, тест считается один раз.

| | 0.8B Q4 | 2B Q4 | 4B Q4 |
|---|---|---|---|
| средний val AUROC по λ (100/300/1000/3000) | 0.799 / 0.812 / **0.814** / 0.805 | 0.791 / 0.807 / 0.817 / **0.818** | 0.810 / 0.827 / 0.840 / **0.845** |
| λ | 1000 | **3000** | **3000** |
| пара | C, 13 | C, **12** | C, **15** |
| глубина слоя | 57 % | 52 % | 48 % |
| val AUROC / AUPRC | 0.8838 / 0.5787 | 0.8948 [0.873, 0.915] / 0.7638 | 0.9218 [0.906, 0.936] / 0.9048 |
| test AUROC | 0.8709 [0.840, 0.900] | **0.8855** [0.865, 0.906] | **0.9180** [0.902, 0.933] |
| test AUPRC | 0.5477 | 0.7587 [0.711, 0.801] | 0.9025 [0.881, 0.923] |
| test Brier / ECE | 0.0792 / 0.0227 | 0.1143 / 0.0447 | 0.1142 / 0.0570 |
| контроль: перемешанные метки (test) | 0.503 ± 0.064 | 0.525 ± 0.016 | 0.522 ± 0.038 |
| контроль: слой 0, C (test) | 0.716 | 0.644 | 0.659 |
| контроль: слой 0, A (test) | 0.684 | 0.656 | 0.672 |

Контроли в норме у обеих моделей: перемешанные метки ≈ 0.5, слой 0 на 0.20–0.27 ниже
победителя. Разрыв val→test отрицательный (2B: −0.009, 4B: −0.004) — тест не «подрос»,
аномалий нет.

Точная цифра слоя у новых размеров неустойчива: у 2B слои 9–14 лежат в 0.885–0.895
(12 против 13 — 0.002), у 4B слои 13–18 в 0.916–0.922 (15 против 16 — 0.002). Устойчива
не конкретная цифра, а **глубина ~50 %**: 12 из 24 и 15 из 32.

Чувствительность к λ тоже низкая: в выбранной паре λ = 1000 даёт у 2B 0.8943 против
0.8948 при 3000, у 4B — 0.9190 против 0.9218, то есть сдвиг λ меняет val на
0.0005–0.003 и на выводы не влияет.

### 19.5. Сравнение размеров

Парный bootstrap по вопросам (`compare_probes.py`, 1000 итераций): у каждой модели своя
метка, поэтому ΔAUROC включает и разную долю правильных ответов.

| сравнение | ΔAUROC test [95 % CI] | доля bootstrap, где B лучше | ΔAUROC val [95 % CI] |
|---|---|---|---|
| 2B vs 0.8B | +0.0154 [−0.019, +0.051] | 0.81 | +0.0116 [−0.024, +0.049] |
| **4B vs 0.8B** | **+0.0482 [+0.018, +0.080]** | **1.00** | +0.0388 [+0.004, +0.077] |
| **4B vs 2B** | **+0.0321 [+0.008, +0.054]** | **1.00** | +0.0271 [+0.003, +0.051] |

Метки различаются сильно: 2B и 0.8B расходятся на 237 из 1186 общих test-строк (20 %),
4B и 0.8B — на 421 из 1194 (35 %), 4B и 2B — на 299 из 1188 (25 %). Базовые доли в test:
0.126 / 0.257 / 0.445, поэтому ΔAUPRC (+0.21 / +0.36 / +0.14) отражает прежде всего рост
доли правильных, а не качество ранжирования; сравнивать его между размерами нельзя.

Итог: **2B статистически не отличается от 0.8B** (интервал задевает ноль, в 19 %
bootstrap-выборок 0.8B выше), **4B достоверно лучше обеих** — интервал не задевает ноль
ни на test, ни на val, а на test во всех 1000 bootstrap-выборках 4B выше.

### 19.6. Что меняется с размером

- **Слой:** ~50 % глубины у всех трёх размеров (13/24, 12/24, 15/32) — как у Gemma
  (19/35, 56 %), gpt-oss (16/24, 70 %) и Nemotron (20/42, 49 %). Точка везде C.
- **Вклад пробы падает по мере роста baseline:**

  | | лучший baseline, test | проба, test | прирост |
  |---|---|---|---|
  | 0.8B Q4 | 0.717 (entropy) | 0.871 | **+0.154** |
  | 2B Q4 | 0.794 (entropy) | 0.886 | **+0.092** |
  | 4B Q4 | 0.878 (entropy) | 0.918 | **+0.040** |

  У 4B скрытые состояния добавляют к первому токену немного: сам baseline уже 0.878.
  Это не дефект пробы, а следствие того, что уверенность первого токена у сильной модели
  лучше связана с правильностью ответа.
- **Базовая доля растёт** (0.118 → 0.253 → 0.454), поэтому AUPRC между размерами не
  сравнивать: для 4B AUPRC 0.90 «высок по построению», как у gpt-oss (0.490).
- **Калибровка пробы хуже** при большей доле: ECE 0.023 → 0.045 → 0.057. Brier при этом
  остаётся вдвое ниже, чем у константного предсказания базовой доли (2B: 0.114 против
  0.190; 4B: 0.114 против 0.247), — проба не «угадывает долю», а ранжирует.
- **Скорость падает** примерно линейно с размером: 8.20 → 6.93 → 4.04 ex/s, полный прогон
  12–25 мин. Серия до 9B на 6 ГБ остаётся доступной.

### 19.7. Артефакты

```
llama-hidden-states.exe -m Qwen3.5-2B-Q4_K_M.gguf \
  --batch data\main.jsonl --generate --max-new-tokens 64 --max-len 1024 \
  --layers all -ngl 99 --out out\main_qwen35_2b_q4

# то же для 4B: --out out\main_qwen35_4b_q4

python label.py --meta out\main_qwen35_2b_q4\meta.jsonl --out out\main_qwen35_2b_q4\labels.csv
python verify_run.py --dir out\main_qwen35_2b_q4 --full --json out\main_qwen35_2b_q4\verify.json
python baseline.py --meta out\main_qwen35_2b_q4\meta.jsonl --labels out\main_qwen35_2b_q4\labels.csv \
  --out out\main_qwen35_2b_q4\baseline.json --scores-out out\main_qwen35_2b_q4\baseline_scores.csv
python probe.py --hidden-a out\main_qwen35_2b_q4\hidden_a.npy \
  --hidden-c out\main_qwen35_2b_q4\hidden_c.npy --meta out\main_qwen35_2b_q4\meta.jsonl \
  --labels out\main_qwen35_2b_q4\labels.csv --out out\main_qwen35_2b_q4\probe.json \
  --curve-out out\main_qwen35_2b_q4\probe_curve.csv \
  --scores-out out\main_qwen35_2b_q4\probe_scores.csv
python compare_probes.py --a out\main_qwen08_q4\probe_scores.csv \
  --b out\main_qwen35_2b_q4\probe_scores.csv --split test \
  --out out\compare_qwen08q4_qwen35_2b_test.json
```

Каталоги `out/main_qwen35_2b_q4/`, `out/main_qwen35_4b_q4/`: `probe.json`,
`probe_curve.csv`, `probe_scores.csv`, `probe_model.npz`, `baseline.json`,
`baseline_scores.csv`, `labels.csv`, `meta.jsonl`, `config.json`, `verify.json`.
Сравнения: `out/compare_qwen08q4_qwen35_{2b,4b}_{test,val}.json`,
`out/compare_qwen35_2b_4b_{test,val}.json` (6 файлов). Пилоты:
`out/pilot_qwen35_2b_q4`, `out/pilot_qwen35_4b_q4`.

### 19.8. Кросс-скоры внутри серии (что даёт скор одной модели на метке другой)

Веса проб между размерами не переносятся: D = 1024 / 2048 / 2560, у пробы
`w` длиной D + 1. `apply_probe_model.py` на такой паре отказывается:
`target D=1024 != probe D=2560`. Переносить можно только **предсказания**:
скор одной модели против метки другой (`cross_probe_scores.py`, метод §16),
на общих строках одного сплита.

**Тест:**

| источник скора → метка | родной AUROC источника | родной AUROC цели | кросс AUROC [95 % CI] | метка → метка | согласие меток | Δ над контролем |
|---|---|---|---|---|---|---|
| 2B → 0.8B | 0.8855 | 0.8701 | 0.7964 [0.760, 0.834] | 0.7687 | 0.800 | +0.028 |
| 4B → 0.8B | 0.9188 | 0.8706 | 0.7945 [0.760, 0.825] | 0.7413 | 0.647 | +0.053 |
| 0.8B → 2B | 0.8701 | 0.8855 | 0.7310 [0.694, 0.766] | 0.6554 | 0.800 | +0.076 |
| 0.8B → 4B | 0.8706 | 0.9188 | 0.7045 [0.675, 0.734] | 0.6073 | 0.647 | +0.097 |
| 4B → 2B | 0.9175 | 0.8854 | 0.8207 [0.791, 0.848] | 0.7910 | 0.748 | +0.030 |
| 2B → 4B | 0.8854 | 0.9175 | 0.7507 [0.723, 0.780] | 0.7247 | 0.748 | +0.026 |

Колонка «метка → метка» — контроль «знать исход другой модели»: AUROC, который даёт
бинарная метка источника как предиктор метки цели (считается в том же JSON как
`cross_label_control`). На val картина та же: кросс AUROC 0.682–0.845 при контроле
0.585–0.835, Δ над контролем +0.001…+0.078 (в направлении 2B → 0.8B — 0.0015, то есть
ничего).

**Как это читать.** Кросс AUROC 0.70–0.82 нельзя сравнивать с 0.5: у моделей одной
серии метки согласуются на 65–80 % строк, и одно знание «ответила ли правильно другая
модель» уже даёт 0.61–0.79. Сверх этого контроля скор добавляет лишь +0.03…+0.10 (на
val местами ≈ 0). Значит, кросс-скор в первую очередь измеряет **общую сложность вопросов
и коррелированность правильности**, а не перенос «направления правильности» между
размерностями. Это согласуется с §16 для разных архитектур (там скор добавлял
+0.03…+0.09 сверх того же контроля) и с ограничением из README §6: перенос весов требует
выученного выравнивания пространств, которое не делалось.

Асимметрия ожидаемая: скор сильной модели лучше ранжирует метку слабой (4B → 0.8B 0.7945),
чем наоборот (0.8B → 4B 0.7045) — редкое событие («0.8B права», доля 0.126) ранжировать
труднее, чем частое (доля 0.445 у 4B). Корреляция скоров между размерами 0.42–0.62 —
то есть скоры и сами по себе похожи, что тоже указывает на общий фактор сложности.

Стратификация по метке источника (§16.1, `cross_probe_strata.py`) для пар внутри серии
**не делалась** — вопрос «остаётся ли сигнал при фиксированном исходе другой модели» для
размеров Qwen 3.5 открыт.

**Артефакты:** 12 файлов `out/cross_{qwen08q4,qwen35_2b,qwen35_4b}_to_..._{test,val}.json`
(6 направлений × 2 сплита); скрипт `pipeline/cross_probe_scores.py`. Перенос весов через
выученное выравнивание пространств (ридж/Procrustes на train) **не делался**: идея
зафиксирована в README §6 как нереализованная, решение от 2026-10-28 — отложить.

## 20. Четвёртый размер: Qwen 3.5 9B в Q4_K_M (шаг 13)

`Qwen3.5-9B-Q4_K_M.gguf` (5.68 ГБ, arch `qwen35`, **32 слоя, D = 4096**, `l_out` на всех
32 слоях). Вход, флаги и протокол пробы — те же, что у 0.8B / 2B / 4B (§18, §19).
Задача та же: довести серию размеров до предела, который влезает в 6 ГБ VRAM.

### 20.1. Прогон

Пилот 200 (`out/pilot_qwen35_9b_q4`): 200/200 ok, 0 `truncated`, `retokenize mismatch`
0/200, ответы осмысленные. Полный прогон (`out/main_qwen35_9b_q4`):

| | значение |
|---|---|
| итог | **6000/6000 ok, 0 skipped, `truncated` 0** |
| время | **2031.1 s (33.9 мин), 2.95 ex/s** |
| `retokenize mismatch` | 11/6000 (0.2 %) |
| массивы | `[6000, 32, 4096]` f16, по 1500 МБ |
| `verify_run.py --full` | **0 failed, 0 warnings** (дубль `bb_956` — как во входе) |

**Подбор `-ngl`.** При 5.68 ГБ весов в 6 ГБ VRAM авто-подбор отказывается
(`failed to fit params to free device memory`), но `-ngl 99` работает: пик VRAM 5860 МиБ
из 6144, вытеснения нет. Замер на 50 строках:

| `-ngl` | пик VRAM | скорость |
|---|---|---|
| **99** | 5860 МиБ | **2.90 ex/s** |
| 30 | 5878 МиБ | 1.96 ex/s |
| 26 | 5383 МиБ | 1.31 ex/s |
| 22 | 4853 МиБ | 1.01 ex/s |

То есть 9B влезает в 6 ГБ целиком, и на CPU-слоях только медленнее. Снижать `-ngl`
не нужно.

**Аномалия измерения, важная для будущих прогонов.** Первый запуск пилота шёл через
`| Tee-Object` и дал 232.2 s (0.86 ex/s) с деградацией по ходу: первые 10 строк 2.5 ex/s,
к 100-й — 0.91. Это не VRAM и не троттлинг: те же 200 строк с перенаправлением в файл
(`> log 2>&1`) прошли за **74.5 s (2.68 ex/s)**. Вывод: полные прогоны выводить только
в файл, `Tee-Object` замедляет процесс в 3 раза (блокировка на записи консоли). На
массивы это не влияет (детерминизм сохранён), но оценка времени по такому пилоту
завышается втрое.

### 20.2. Разметка

| | 9B Q4 |
|---|---|
| strict | 0.572 (3430/6000) |
| relaxed | 0.575 (3451) |
| `filtered_a` | 0.567 (3402) |
| `filtered_b` | **0.570 (3420)** |
| null | **0** |
| strict по сплитам | 0.583 / 0.554 / 0.555 |
| `filtered_b` по сплитам | 0.582 / 0.552 / 0.553 |
| `strict ≠ relaxed` | 21 строка |

Пустых, обрезанных и вырожденных ответов нет вообще — впервые в серии. Ответы самые
короткие: в среднем 11.7 символа (медиана 10, p95 23) против 29.5 у 0.8B, 20.7 у 2B и
13.5 у 4B; всё это потому, что 9B не уходит в развёрнутый текст и не упирается в 64
токена (0 обрезок против 20–22 у предыдущих размеров). Доля правильных растёт до 0.570 —
это уже уровень «больше половины», чего в серии не было.

Пилот (`out/pilot_qwen35_9b_q4`, разметка добавлена) даёт ту же картину: strict 0.605 на
200 строках против 0.572 на полном наборе, `null` 0, одна строка `strict ≠ relaxed`.

### 20.3. Базовые сигналы

| | val | test |
|---|---|---|
| logprob | 0.859 [0.838, 0.878] | 0.870 [0.850, 0.890] |
| entropy | 0.869 [0.849, 0.888] | 0.877 [0.856, 0.897] |
| test AUPRC (logprob / entropy) | — | 0.881 / 0.888 |
| ECE после калибровки (logprob / entropy) | 0.055 / 0.052 | 0.049 / 0.045 |
| сырая `exp(lp0)`, ECE | 0.040 | 0.070 |
| базовая доля | 0.552 | 0.553 |

**Baseline вышел на плато:** у 4B было 0.870 / 0.878, у 9B — 0.870 / 0.877, то есть
прирост от 4B к 9B нулевой. Это первое наблюдение §20.6: первый токен у моделей 4B и 9B
одинаково хорошо связан с правильностью ответа.

### 20.4. Проба

Протокол не менялся: сетка λ `{100, 300, 1000, 3000}`, точки A/C, все 32 слоя, пара
(точка, слой) по max val AUROC, тест считается один раз.

| | 9B Q4 |
|---|---|
| средний val AUROC по λ (100/300/1000/3000) | 0.794 / 0.809 / 0.822 / **0.826** |
| λ | **3000** |
| пара | **C, слой 16** (ровно 50 % глубины) |
| val AUROC / AUPRC | 0.9120 [0.896, 0.926] / 0.9278 |
| **test AUROC** | **0.9172 [0.901, 0.933]** |
| test AUPRC | 0.9271 |
| test Brier / ECE | 0.1143 / 0.0240 (после Platt 0.0149) |
| контроль: перемешанные метки | 0.531 ± 0.027 (5 перестановок) |
| контроль: слой 0, A / C | 0.655 / 0.661 |

Кривая по слоям обычная: у точки C максимум в середине (16: 0.9120, соседи 17: 0.9112,
15: 0.9087, 18: 0.9076 — разброс 0.004), у точки A — в глубоких слоях (30: 0.8637,
31: 0.8622), на слое 0 минимум (C 0.6162, A 0.6531). То есть A устойчиво хуже C на
0.05–0.06, как и у 2B/4B.

Чувствительность к λ низкая: в паре C/16 λ = 1000 даёт 0.9098 против 0.9120 при 3000
(разница 0.002) — сетка держится, менять её не нужно. Разрыв val→test положительный
(+0.005), как у Gemma (§14): тест чуть выше val, интервалы перекрываются; аномалией не
считаем и тест не пересчитываем.

Детерминизм: повторный запуск (`probe2.json`, `probe2_curve.csv`, `probe2_scores.csv`)
даёт побайтово те же `probe_curve.csv` и `probe_scores.csv` (SHA-256 совпадают).

### 20.5. Сравнение с другими размерами

Парный bootstrap по вопросам (`compare_probes.py`, 1000 итераций, seed 42):

| сравнение | ΔAUROC test [95 % CI] | доля bootstrap, где B лучше | ΔAUROC val [95 % CI] |
|---|---|---|---|
| 9B vs 0.8B | **+0.0472 [+0.016, +0.081]** | **1.00** | +0.0283 [−0.003, +0.064] |
| 9B vs 2B | **+0.0307 [+0.007, +0.055]** | **0.99** | +0.0172 [−0.006, +0.041] |
| **9B vs 4B** | **−0.0002 [−0.016, +0.017]** | 0.53 | −0.0100 [−0.027, +0.007] |

**9B достоверно лучше 0.8B и 2B, но не отличается от 4B** — на тесте разница ровно
−0.0002, то есть ноль, и в 53 % bootstrap-выборок 9B выше. На val 4B даже чуть выше
(0.9218 против 0.9120), но интервал задевает ноль.

Метки при этом разные, и это важно для интерпретации: на test 9B права там, где 4B
ошибается, на 186 строках, а 4B права там, где 9B ошибается, — на 54 (согласие 80 %).
То есть 9B объективно отвечает лучше (доля правильных 0.570 против 0.454), но проба
этот прирост **не отражает**: обе упёрлись в 0.917–0.918 AUROC. ΔAUPRC между ними
(+0.025) отражает рост базовой доли, а не качество ранжирования.

### 20.6. Насыщение: что происходит между 4B и 9B

Главный результат шага 13 — не «9B лучше», а **плато по обеим величинам сразу**:

| | 0.8B Q4 | 2B Q4 | 4B Q4 | 9B Q4 |
|---|---|---|---|---|
| слоёв × D | 24 × 1024 | 24 × 2048 | 32 × 2560 | 32 × 4096 |
| время | 731.8 s (8.20 ex/s) | 866.0 s (6.93 ex/s) | 1483.5 s (4.04 ex/s) | 2031.1 s (2.95 ex/s) |
| `truncated` | 22 | 32 | 20 | **0** |
| `filtered_b` | 0.118 | 0.253 | 0.454 | **0.570** |
| Базовые сигналы на тесте: logprob / энтропия | 0.680 / 0.717 | 0.783 / 0.794 | 0.870 / 0.878 | **0.870 / 0.877** |
| проба: λ / пара | 1000 / C 13 | 3000 / C 12 | 3000 / C 15 | **3000 / C 16** |
| глубина слоя | 57 % | 52 % | 48 % | **50 %** |
| val AUROC | 0.8838 | 0.8948 | **0.9218** | 0.9120 |
| **test AUROC** | 0.8709 | 0.8855 | **0.9180** | **0.9172** |
| прирост пробы над энтропией первого токена | **+0.154** | **+0.092** | **+0.040** | **+0.040** |

Как это читать:

- **Доля правильных продолжает расти** (0.118 → 0.253 → 0.454 → 0.570), то есть модель
  становится лучше по существу. Растёт и baseline, но только до 4B.
- **Качество пробы упирается в ~0.918 на 4B и дальше не растёт** (0.9180 → 0.9172).
- **Прирост пробы над baseline перестал падать:** +0.040 и у 4B, и у 9B. Раньше он
  сокращался вдвое на каждом шаге (+0.154 → +0.092 → +0.040), потому что baseline
  догонял. У 9B baseline не вырос, и прирост остался тем же. Это означает, что
  4B/9B находятся в одном режиме: первый токен объясняет примерно столько же, сколько
  объяснял, а скрытые состояния добавляют фиксированные ~0.04.
- **Ошибки 4B и 9B разные, а проба их ранжирует одинаково.** 9B отвечает правильно на
  186 test-строках, где 4B ошибается, 4B — на 54, где ошибается 9B; при этом AUROC проб
  совпадает до третьего знака. Значит потолок ~0.92 — свойство **признака** (один
  вектор скрытого состояния в точке C, линейная логистическая регрессия), а не объёма
  знаний модели: дальнейший рост числа правильных ответов не превращается в лучший
  ранжирующий сигнал. Проверить это дальше можно только другим признаком (несколько
  слоёв/позиций, нелинейность) — это выходит за замороженный протокол и не делалось.

### 20.7. Кросс-скоры с 9B (тест)

| источник скора → метка | родная проба | кросс AUROC [95 % CI] | контроль «метка → метка» | Δ над контролем | согласие меток |
|---|---|---|---|---|---|
| 9B → 0.8B | 0.9181 | 0.6667 [0.639, 0.696] | 0.5945 | +0.072 | 0.553 |
| 0.8B → 9B | 0.8709 | 0.7708 [0.737, 0.806] | 0.7129 | +0.058 | 0.553 |
| 9B → 2B | 0.9162 | 0.7379 [0.712, 0.765] | 0.6908 | +0.047 | 0.661 |
| 2B → 9B | 0.8855 | 0.8145 [0.790, 0.840] | 0.7470 | +0.068 | 0.661 |
| 9B → 4B | 0.9178 | 0.8148 [0.792, 0.838] | 0.8093 | **+0.006** | 0.800 |
| 4B → 9B | 0.9180 | 0.8605 [0.839, 0.883] | 0.8097 | +0.051 | 0.800 |

Выводы §19.8 сохраняются: кросс AUROC нельзя сравнивать с 0.5, корректный нулевой
уровень — контроль «метка → метка» (0.59–0.81), и сверх него скор даёт +0.006…+0.072.

Две новые детали:

- **Пара 4B ↔ 9B почти вырождена:** согласие меток 0.800, корреляция скоров 0.739,
  а скор 9B против метки 4B даёт 0.8148 при контроле 0.8093 — то есть +0.006, ничего.
  Скор 9B практически избыточен относительно знания «права ли 4B».
- **Асимметрия здесь развернулась:** 9B → 0.8B (0.667) хуже, чем 0.8B → 9B (0.771).
  Это не про силу моделей, а про базовую долю цели: у 9B положительных 0.55, у 0.8B —
  0.13, и ранжировать редкие положительные чужой меткой труднее. Поэтому направление
  кросс-сравнений между разными парами размеров читать нельзя; годятся только пары
  «скор → своя метка / чужая метка» внутри одного направления.

### 20.8. Артефакты

```
llama-hidden-states.exe -m Qwen3.5-9B-Q4_K_M.gguf \
  --batch data\main.jsonl --generate --max-new-tokens 64 --max-len 1024 \
  --layers all -ngl 99 --out out\main_qwen35_9b_q4      # 2031.1 s

python label.py --meta out\main_qwen35_9b_q4\meta.jsonl --out out\main_qwen35_9b_q4\labels.csv
python verify_run.py --dir out\main_qwen35_9b_q4 --full --json out\main_qwen35_9b_q4\verify.json
python baseline.py --meta out\main_qwen35_9b_q4\meta.jsonl \
  --labels out\main_qwen35_9b_q4\labels.csv --out out\main_qwen35_9b_q4\baseline.json \
  --scores-out out\main_qwen35_9b_q4\baseline_scores.csv
python probe.py --hidden-a out\main_qwen35_9b_q4\hidden_a.npy \
  --hidden-c out\main_qwen35_9b_q4\hidden_c.npy --meta out\main_qwen35_9b_q4\meta.jsonl \
  --labels out\main_qwen35_9b_q4\labels.csv --out out\main_qwen35_9b_q4\probe.json \
  --curve-out out\main_qwen35_9b_q4\probe_curve.csv \
  --scores-out out\main_qwen35_9b_q4\probe_scores.csv          # ~37 мин CPU
python compare_probes.py --a out\main_qwen35_4b_q4\probe_scores.csv \
  --b out\main_qwen35_9b_q4\probe_scores.csv --split test \
  --out out\compare_qwen35_4b_qwen35_9b_test.json
```

Каталог `out/main_qwen35_9b_q4/`: `probe.json`, `probe_curve.csv`, `probe_scores.csv`,
`probe_model.npz`, `baseline.json`, `baseline_scores.csv`, `labels.csv`, `meta.jsonl`,
`config.json`, `verify.json`, плюс `probe2*` (проверка детерминизма). Сравнения:
`out/compare_qwen08q4_qwen35_9b_{test,val}.json`,
`out/compare_qwen35_2b_qwen35_9b_{test,val}.json`,
`out/compare_qwen35_4b_qwen35_9b_{test,val}.json` (6 файлов). Кросс-скоры: 12 файлов
`out/cross_*_qwen35_9b_*` / `out/cross_qwen35_9b_to_*`. Пилот: `out/pilot_qwen35_9b_q4`.

---

## 21. Пятая модель: Gemma 4 E4B (шаг 15)

### 21.1. Прогон

`gemma-4-E4B-it-Q4_K_M.gguf`, архитектура `gemma4`, **42 слоя, D = 2560**, все 42 слоя
эмитят `l_out` (автоопределение ничего не выбросило). Вход `data/main.jsonl`, флаги
`--generate --max-new-tokens 64 --max-len 1024 --layers all -ngl 99`, локально на
RTX 3050 6 ГБ.

| | значение |
|---|---|
| пилот 200 | 200/200 ok, 0 skipped, 0 `truncated`, 43.1 s (4.64 ex/s), mismatch 0/200 |
| полный прогон | **6000/6000 ok, 0 skipped, `truncated` 1**, 1216.4 s (4.93 ex/s) |
| `retokenize mismatch` | 12/6000 (0.2 %) |
| массивы | `[6000, 42, 2560]` f16, по 1 290 240 000 байт (1.20 ГиБ) |
| `verify_run.py --full` | 0 failed, сплиты 3600/1200/1200, дубль `bb_956` совпадает с входом |
| конфиг | `n_layers` 42, `layers_requested` 42, `template: true`, `thinking: false`, `max_new_tokens` 64 |

Пилот предсказал полный прогон с ошибкой 6 % (43.1 × 30 = 1293 s против 1216 s).

### 21.2. Разметка

| правило | значение |
|---|---|
| strict | 2332/5999 = 0.389 (test 0.388, val 0.373, train 0.394) |
| relaxed | 2349/5999 = 0.392 |
| `filtered_a` | 2279/5999 = 0.380 |
| **`filtered_b`** | **2295/5999 = 0.383** (test 454/1200 = 0.378) |
| null | 1 (`qg_3418`) |
| strict ≠ relaxed | 17 строк |

Аномалии: пустых ответов **0**, маркеров `<|channel>` / `thought` **0**, ответы короткие
(средняя длина 15.3 символа, медиана 10, p95 52, максимум 322). 142 строки короче
3 символов — это нормальные короткие факты (`97`, `ER`, `M6`, `Pa`), а не вырождение.
Единственный `truncated` — `qg_3418`: отказной ответ про внутренние документы Cryos,
обрезан на 64 токенах, метка пустая (в `meta.jsonl` при этом сохранены `generated: true`,
`truncated: true`, `pos_a`/`pos_c`/`logprobs`/`entropies`).

Для сравнения: у E2B strict 0.182 и 25 null (9 нулевых + 3 вырожденных ответа + 13
обрезанных). E4B ведёт себя чище и отвечает правильно в 2.1 раза чаще.

### 21.3. Базовые сигналы

| сплит | score | AUROC | AUPRC | ECE (калибр.) | ECE (сырая) |
|---|---|---|---|---|---|
| val (1200, 444+) | logprob | 0.827 [0.804, 0.850] | 0.759 | 0.063 | 0.281 |
| val | entropy | 0.848 [0.825, 0.870] | 0.777 | 0.048 | — |
| **test (1200, 454+)** | **logprob** | **0.843 [0.819, 0.865]** | 0.762 | 0.061 | 0.279 |
| **test** | **entropy** | **0.861 [0.840, 0.883]** | 0.778 | 0.045 | — |

Сырая вероятность `exp(lp0)` не калибрована (ECE 0.279) — как и у остальных моделей:
первый токен почти всегда служебный. Для сравнения baseline test: 0.8B 0.680/0.717,
2B 0.783/0.794, 4B 0.870/0.878, 9B 0.870/0.877, E2B 0.705/0.712, gpt-oss 0.828/0.841,
Nemotron 0.802/0.816.

### 21.4. Проба

Средний val AUROC по сетке λ (по всем 84 конфигурациям: 2 точки × 42 слоя):

| λ | 100 | 300 | 1000 | **3000** |
|---|---|---|---|---|
| средний val AUROC | 0.8244 | 0.8392 | 0.8484 | **0.8491** |

λ = 3000 выбран формально (отрыв от 1000 всего 0.0007), пара — **точка C, слой 21**
(val 0.9249). Точка A на своём лучшем слое (40) даёт 0.8748, то есть C лучше на +0.05 —
как у всех предыдущих моделей.

| метрика | val | **test** |
|---|---|---|
| AUROC | 0.9249 [0.910, 0.939] | **0.9312 [0.917, 0.944]** |
| AUPRC | 0.8788 [0.846, 0.907] | 0.8922 [0.867, 0.916] |
| Brier | 0.1074 | 0.1040 |
| ECE | 0.0451 | 0.0451 (после Платта 0.0178) |
| базовая доля | 0.370 | 0.378 |

Контроли:
- перемешанные метки (5 перестановок): test AUROC **0.498 ± 0.048**;
- слой 0: A 0.674 (val) / 0.683 (test), C 0.754 / 0.757 — заметно ниже победителя;
- разрыв val→test **+0.006** (тест выше), как у E2B (+0.027), и в отличие от Qwen.

Устойчивость выбора слоя при λ = 3000: слои 20, 19, 23, 24, 25 отстают от 21-го на
0.0002 / 0.0025 / 0.0033 / 0.0044 / 0.0049, слой 17 — на 0.0163. Плато шириной ~7 слоёв,
точный номер нестабилен (±3), глубина 21/42 = 50 % — общая закономерность (13/24,
12/24, 15/32, 16/32, 19/35, 16/24).

**Детерминизм подтверждён.** Повторный запуск тех же команд в отдельные файлы `probe2*`
дал те же λ (3000), ту же пару (C / 21) и те же метрики; `probe_curve.csv` и
`probe_scores.csv` совпали побайтово (SHA-256 `E8DEC092…9910` и `4A6B9135…C505`).
Оригиналы `probe.*` не перезаписывались.

### 21.5. Сравнение со всеми моделями

Парный bootstrap по вопросам (`compare_probes.py`, 1000 итераций, seed 42). Метки у
моделей разные, поэтому ΔAUROC включает и разную долю правильных ответов — это
сравнение предсказаний, а не «силы» моделей.

| сравнение (test) | ΔAUROC [95 % CI] | доля выборок, где E4B выше | согласие меток | n общих строк |
|---|---|---|---|---|
| E4B vs E2B | −0.0033 [−0.023, +0.015] | 0.36 | 0.746 | 1194 |
| E4B vs Qwen3.5-0.8B Q4 | **+0.0606 [+0.030, +0.092]** | 1.00 | 0.707 | 1196 |
| E4B vs Qwen3.5-2B Q4 | **+0.0452 [+0.021, +0.068]** | 1.00 | 0.784 | 1190 |
| E4B vs Qwen3.5-4B Q4 | +0.0130 [−0.005, +0.031] | 0.93 | 0.785 | 1198 |
| E4B vs Qwen3.5-9B Q4 | +0.0141 [−0.006, +0.032] | 0.92 | 0.747 | 1200 |
| E4B vs gpt-oss-20b | +0.0058 [−0.013, +0.024] | 0.71 | 0.763 | 1192 |
| E4B vs Nemotron 3 Nano 4B | **+0.0494 [+0.028, +0.072]** | 1.00 | 0.767 | 1200 |

На val картина та же: E2B 0.908 против 0.925 (Δ +0.016 [−0.003, +0.037]), 0.8B
+0.041 [+0.009, +0.075], 2B +0.031 [+0.007, +0.053], 4B +0.003 [−0.014, +0.022],
9B +0.013 [−0.005, +0.032], gpt-oss +0.009 [−0.009, +0.027], Nemotron +0.019
[−0.003, +0.040].

Итог: E4B достоверно лучше 0.8B, 2B и Nemotron; от E2B, 4B, 9B и gpt-oss статистически
**не отличается**. Точечно 0.9312 — второй результат из девяти прогонов после E2B
(0.9351), и разница с ней в пользу E2B, но по интервалу это тоже ноль.

AUPRC между моделями не сравнивать: у E4B 0.8922 против 0.9271 у 9B и 0.9197 у gpt-oss
из-за базовой доли (0.378 против 0.553 и 0.482).

### 21.6. Общий потолок: восемь моделей, четыре семейства

| модель | слои × D | `filtered_b` | baseline: logprob / энтропия | проба | глубина | test AUROC | прирост над энтропией |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B Q4 | 24 × 1024 | 0.118 | 0.680 / 0.717 | C 13 | 57 % | 0.8709 | +0.154 |
| Qwen3.5-2B Q4 | 24 × 2048 | 0.253 | 0.783 / 0.794 | C 12 | 52 % | 0.8855 | +0.092 |
| Qwen3.5-4B Q4 | 32 × 2560 | 0.454 | 0.870 / 0.878 | C 15 | 48 % | 0.9180 | +0.040 |
| Qwen3.5-9B Q4 | 32 × 4096 | 0.570 | 0.870 / 0.877 | C 16 | 50 % | 0.9172 | +0.040 |
| Gemma 4 E2B | 35 × 1536 | 0.182 | 0.705 / 0.712 | C 19 | 54 % | **0.9351** | +0.223 |
| **Gemma 4 E4B** | 42 × 2560 | 0.383 | 0.843 / 0.861 | C 21 | 50 % | **0.9312** | **+0.070** |
| gpt-oss-20b | 24 × 2880 | 0.490 | 0.828 / 0.841 | C 16 | 67 % | 0.9248 | +0.084 |
| Nemotron 3 Nano 4B | 17 из 42 × 3136 | 0.285 | 0.802 / 0.816 | C 20 | 49 % | 0.8819 | +0.066 |

Читается так:

1. **Потолок 0.92–0.935 один на все семейства.** Внутри мощной группы (0.9248–0.9351)
   все парные различия накрывают ноль; ниже стоят только 0.8B, 2B и Nemotron.
2. **Рост знаний не превращается в рост пробы.** E4B вдвое крупнее E2B и отвечает
   правильно в 2.1 раза чаще (0.383 против 0.182), но её проба не лучше; у Qwen 3.5 то
   же самое произошло между 4B и 9B. Причина, видимо, в признаке (один вектор слоя C +
   линейная логистика), а не в модели: ошибки E2B и E4B разные (метки расходятся на
   25 % строк), а ранжируются они одинаково хорошо.
3. **Прирост над baseline зависит от информативности первого токена.** У E4B энтропия
   первого токена 0.861 при доле правильных 0.383, у Qwen4B — 0.878 при 0.454: первый
   токен Gemma «врёт» чаще, поэтому скрытые состояния добавляют +0.070 против +0.040
   при том же итоговом AUROC. У E2B, где baseline совсем слабый (0.712), прирост +0.223.
4. **На единицу знаний Gemma эффективнее:** при 0.383 правильных E4B даёт 0.9312,
   Qwen 2B при 0.253 — 0.8855, Qwen 4B при 0.454 — 0.9180. Абсолютный потолок тот же.
5. **Глубина снова ~50 %** (21/42) и снова «плато» из ~7 слоёв в пределах 0.005.

### 21.7. Кросс-скоры и перенос весов (D совпадает с Qwen 4B)

`cross_probe_scores.py`, test:

| пара | своя проба A / B | A → метка B | B → метка A | контроль «метка → метка» | корреляция скоров | согласие меток |
|---|---|---|---|---|---|---|
| E2B ↔ E4B | 0.9351 / 0.9318 | E4B→E2B **0.8358** [0.804, 0.867] | E2B→E4B **0.7358** [0.707, 0.763] | 0.675 / 0.801 | 0.517 | 0.746 |
| Qwen3.5-4B ↔ E4B | 0.9180 / 0.9311 | E4B→4B **0.8005** [0.774, 0.826] | 4B→E4B **0.8323** [0.808, 0.856] | 0.789 / 0.775 | 0.633 | 0.785 |

- Внутри Gemma направление «сильная → слабая» (0.836 при контроле 0.675) заметно выше
  нулевого уровня, а обратное (0.736 при контроле 0.801) — **ниже** него. Это не симметрия
  силы моделей, а разница базовых долей: скор E2B ранжирует «трудные вопросы», а не
  «правильность E4B».
- Между семействами при одинаковом D = 2560 оба направления чуть выше контроля
  (+0.012 и +0.057): сверх общей сложности вопросов переносится немного.

**Перенос весов при совпадающем D не работает.** `apply_probe_model.py` впервые
срабатывает без ошибки размерности (2560 = 2560):

| что применяем | к каким состояниям | test AUROC |
|---|---|---|
| проба E4B | Qwen3.5-4B | **0.3252** |
| проба Qwen3.5-4B | Gemma 4 E4B | **0.4288** |

То есть хуже случайного: пространства разные, и совпадения размерности для переноса
недостаточно. Это прямой аргумент в пользу выученного выравнивания (Procrustes/ридж),
которое пока не делалось.

### 21.8. Артефакты

```
llama-hidden-states.exe -m gemma-4-E4B-it-Q4_K_M.gguf \
  --batch data\main.jsonl --generate --max-new-tokens 64 --max-len 1024 \
  --layers all -ngl 99 --out out\main_gemma4e4b      # 1216.4 s

python label.py --meta out\main_gemma4e4b\meta.jsonl --out out\main_gemma4e4b\labels.csv
python verify_run.py --dir out\main_gemma4e4b --full --json out\main_gemma4e4b\verify.json
python baseline.py --meta out\main_gemma4e4b\meta.jsonl \
  --labels out\main_gemma4e4b\labels.csv --out out\main_gemma4e4b\baseline.json \
  --scores-out out\main_gemma4e4b\baseline_scores.csv
python probe.py --hidden-a out\main_gemma4e4b\hidden_a.npy \
  --hidden-c out\main_gemma4e4b\hidden_c.npy --meta out\main_gemma4e4b\meta.jsonl \
  --labels out\main_gemma4e4b\labels.csv --out out\main_gemma4e4b\probe.json \
  --curve-out out\main_gemma4e4b\probe_curve.csv \
  --scores-out out\main_gemma4e4b\probe_scores.csv          # ~19 мин CPU
python compare_probes.py --a out\main_gemma4e2b\probe_scores.csv \
  --b out\main_gemma4e4b\probe_scores.csv --split test \
  --out out\compare_gemma4e2b_gemma4e4b_test.json
python cross_probe_scores.py --scores-a out\main_qwen35_4b_q4\probe_scores.csv \
  --labels-a out\main_qwen35_4b_q4\labels.csv --scores-b out\main_gemma4e4b\probe_scores.csv \
  --labels-b out\main_gemma4e4b\labels.csv --split test \
  --out out\cross_qwen35_4b_q4_gemma4e4b_test.json
python apply_probe_model.py --model out\main_gemma4e4b\probe_model.npz \
  --dir out\main_qwen35_4b_q4 --split test \
  --out out\probe_from_gemma4e4b_on_qwen35_4b_test.json
```

Каталог `out/main_gemma4e4b/`: `probe.json`, `probe_curve.csv`, `probe_scores.csv`,
`probe_model.npz` (63 КБ), `baseline.json`, `baseline_scores.csv`, `labels.csv`,
`meta.jsonl`, `verify.json`, `config.json`; проверка детерминизма — `probe2*`
(`probe2.json`, `probe2_curve.csv`, `probe2_scores.csv`, `probe2_model.npz`, побайтово
совпадает с оригиналами). Сравнения: 14 файлов
`out/compare_*_gemma4e4b_{test,val}.json` (7 моделей × 2 сплита). Кросс-скоры: 4 файла
`out/cross_{gemma4e2b,qwen35_4b_q4}_gemma4e4b_{test,val}.json`. Перенос весов: 2 файла
`out/probe_from_{gemma4e4b_on_qwen35_4b,qwen35_4b_on_gemma4e4b}_test.json`.
Пилот: `out/pilot_gemma4e4b` (43.1 s).

## 22. Gemma 4 12B: непригодный прогон, причина и исправление (шаг 16)

Модель `gemma-4-12b-it-Q4_K_M.gguf` (arch `gemma4`, 48 слоёв, D = 3840, 6.63 ГиБ) на
локальной 3050 не помещается, поэтому прогон шёл на Kaggle (2 × T4). Первый прогон оказался
непригодным, и разбор причины вскрыл дефект инструмента, который действовал на всех моделях
с `add_bos_token = true`.

### 22.1. Прогон v1 и почему он непригоден

Ядро `odinodinodin/hs-gemma4-12b`, 2026-11-01, пин `d4cff114c`, флаги `--generate
--max-new-tokens 64 --max-len 1024 --layers all -ngl 99`, вход `data\main.jsonl`.

| | значение |
|---|---|
| итог | 6000/6000 `ok`, 0 `skipped`, `truncated` **2298 (38.3 %)**, `retokenize mismatch` 12 |
| время | 8736.8 s (0.69 ex/s на 2 × T4) |
| массивы | `[6000, 48, 3840]` f16, по 2.1 ГиБ |
| `verify_run.py --full` | 0 failed (целостность в порядке) |
| разметка | `correct_strict` / `correct_relaxed` = **9 / 3702 = 0.002**, null 2298 (все `truncated`) |

Ответы — заглушки, повторяющие формулировку инструкции: `The answer is the answer.` (880),
`The correct answer is **C**.` (598), `The correct answer is the first option.` (312),
`The correct answer is **A**.` (147), `The answer is the answer, no explanation.` (86),
`The correct answer is the one that states the correct answer.` (67). Обрезанные строки —
те же шаблоны в цикле или утечка служебных маркеров (`<|channel>thought <channel|>…`, 316),
доля деградаций по сплитам одинаковая (0.382 / 0.387 / 0.382). Пилот 40 строк
(`out\pilot_gemma4_12b`) воспроизвёл ту же картину.

Каталоги `out\main_gemma4_12b` и `out\pilot_gemma4_12b` помечены `README-invalid.md`,
в анализ не идут и не удаляются (свидетельство; `meta.jsonl` — единственный след деградации).

### 22.2. Дело не в версии llama.cpp

| ядро | что проверяло | результат |
|---|---|---|
| `hs-gemma4-12b-debug` | master + `llama-completion`, ручной промпт | **8/8** |
| `hs-gemma4-12b-pin-gpu` | наш инструмент на пине, 1 GPU и 2 GPU | **0/8**, ответы дословно одинаковые |
| `hs-gemma4-12b-master-gate` v1 | наш инструмент на master | **0/8**, пилот 200: `truncated` 86, мета-текст 137, 0.50 ex/s |

Из этого следовало: пин и master ведут себя одинаково, а `llama-completion` на том же
master и той же модели отвечает правильно. Значит, инструмент подаёт модели **не тот
промпт/не те токены**, что `llama-cli`. Версия llama.cpp (пин `d4cff114c` = 2026-07-03,
модель выпущена 2026-07-09) причиной не была.

### 22.3. Причина: потерянный ведущий `<bos>`

Чат-шаблон Gemma печатает в начале `{{ bos_token }}`. llama.cpp при рендеринге ставит
`inputs.add_bos = llama_vocab_get_add_bos()` (у 12B `add_bos_token = true`) и **вырезает**
этот `<bos>` из результата, ожидая, что токенизатор добавит токен обратно — так делает
`llama-cli`: `common_tokenize(ctx, prompt, true, true)` (`tools/completion/completion.cpp:279`).
Наш пакетный режим токенизировал шаблонный промпт с `add_special=false`
(`hidden-states.cpp`: `no_template ? add_bos : false`), то есть BOS терялся.

Проверено на самом GGUF без загрузки весов (`hs-prompt-dump`, `vocab_only`):

| | значение |
|---|---|
| отрендеренный промпт | 132 символа, начинается с `<\|turn>user`, `<bos>` нет |
| `add_special=false` (как было) | 27 токенов, первый `105` = `<\|turn>` |
| `add_special=true` (как `llama-cli`) | **28 токенов, первый `2` = `<bos>`** |

Одиночный режим (v1) всегда передавал `add_bos`, поэтому расхождение «пакетный vs
одиночный» проверками не ловилось: эти ветки сравнивались на `--no-template`, где обе
брали `add_bos`.

### 22.4. Второй, мелкий дефект: `suppress_tokens`

`tokenizer.ggml.suppress_tokens` у 12B — `[258882, 258883]` = `<image|>`, `<audio|>`.
До 2026-07-29 llama.cpp применял их внутри графа; коммит `afeebe103` («move
suppress_tokens handling to common/sampling») перенёс это в цепочку сэмплера и добавил
`llama_vocab_get_suppress_tokens`. Наш greedy-argmax сэмплера не имеет, поэтому на master
эти токены стали доступны для выбора. Теперь они пропускаются явно (`hs_argmax`).
На пине правка ничего не меняет (подавление там ещё в графе), у остальных локальных GGUF
ключа нет.

### 22.5. Правки в коде

1. токенизация шаблонного промпта с `add_bos`, как `llama-cli` (не меняет `--no-template`):
2. `hs_argmax()` — общий жадный выбор токена, пропускает подавленные моделью токены
   (только под `#if __has_include("json.h")`, т.е. когда API есть);
3. порт на master: `res.prompt.str()` вместо `res.prompt` и `#include "json.h"` — обе
   вставки под тем же `#if __has_include`, поэтому один исходник собирается и на пине
   (`D:\llama_pin_cpu`), и на master (`D:\llama_master_cpu`), rc=0 на обоих.

Диагностика, которой не было раньше: `hs-prompt-dump` (`examples/hidden-states/prompt_dump.cpp`,
таргет `hs-prompt-dump`, `vocab_only`, веса не грузятся) печатает отрендеренный промпт,
наличие BOS в тексте и id токенов при `add_special=false/true`. Именно он показал 27 против
28 токенов.

### 22.6. Какие уже сделанные прогоны это затрагивает

Механизм включается у моделей с `add_bos_token = true`:

| модель | `add_bos` | BOS в шаблоне | `false` | `true` |
|---|---|---|---|---|
| gemma-4 E2B / E4B / 12B / 26B | true | да | первый токен `105` `<\|turn>` | `2` `<bos>` |
| nemotron_h 4B | true | нет | первый `10` | `1` |
| LFM2.5-1.2B Instruct/Thinking | true | да | первый `6` | `1` |
| Qwen3.5 0.8B…9B | false | нет | 28 токенов | **те же 28** |
| gpt-oss-20b | false | нет | 82 токена | **те же 82** |

Три готовых прогона шли без `<bos>`: Gemma 4 E2B (`out\main_gemma4e2b`, strict 0.168),
Gemma 4 E4B (`out\main_gemma4e4b`, 0.389), Nemotron 3 Nano 4B
(`out\main_nemotron3nano4b_v2`, 0.295). Ответы там осмысленные, пробы прошли контроли,
поэтому артефакты **не пересчитываются и не удаляются**: это измерения на промпте без
ведущего `<bos>`, а не на промпте `llama-cli`. При сравнении с новыми прогонами тех же
моделей надо помнить про разницу в один токен. Qwen 3.5 и gpt-oss правка не затрагивает.

### 22.7. Гейт v2: после правок модель отвечает нормально

Ядро `odinodinodin/hs-gemma4-12b-master-gate` v2, 2026-11-02, master `785322d`
(2026-11-01), сборка 1520.3 s, 28.6 мин сессии, 0.47 ч квоты.

| | v1 (без правок) | v2 (с правками) |
|---|---|---|
| easy8 | 0/8, 7 из 8 обрезаны | **8/8** |
| мета-текст в easy8 | 7 из 8 | **0** |
| пилот 200 | `truncated` 86, мета-текст 137 | `truncated` **1**, мета-текст **0** |
| скорость | 0.50 ex/s | **2.61 ex/s** |
| оценка 6000 строк | ~3.3 ч | **38.4 мин** |

Ответы: `William Shakespeare`, `Paris`, `51`, `Leonardo da Vinci`, `Mars`, `Au`,
`Giuseppe Verdi`, `Rudyard Kipling`; в пилоте — `Hyperlink`, `The Producers`, `Bhutan`,
`The Beatles`, `Persuasion`, `Rudyard Kipling`. Ускорение в 5.2 раза — следствие того, что
модель перестала уходить в вырожденные повторы (обрезанные строки были самыми долгими).

### 22.8. Что дальше

Полный прогон 12B — в **новый** каталог `out\main_gemma4_12b_v3`, на пине (остальные
прогоны сделаны на нём) с теми же флагами; гейт в том же ядре теперь проверяет не только
счётчики, но и ответы: easy8 ≥ 7/8 (ожидание 8/8), 0 мета-текста и 0 утечек `<|channel>`
в пилоте 40 строк. Ожидаемое время по гейту — около 40 мин на 2 × T4.

### 22.9. Команды

```powershell
# диагностика промпта: без весов, только словарь
llama.cpp-hiddenstates\build\bin\Release\hs-prompt-dump.exe <gguf>

# гейт (master + наши правки), Kaggle
powershell -File kaggle\gemma4_12b_hs_master\push.ps1
powershell -File kaggle\watch.ps1 -Kernel odinodinodin/hs-gemma4-12b-master-gate `
  -IntervalSec 60 -LogDir kaggle\gemma4_12b_hs_master\out

# полный прогон (пин + правки), Kaggle: easy8 -> пилот 40 -> 6000
powershell -File kaggle\gemma4_12b\push.ps1 -SkipDataset
powershell -File kaggle\watch.ps1 -Kernel odinodinodin/hs-gemma4-12b `
  -IntervalSec 60 -LogDir kaggle\gemma4_12b\out
```

Файлы: `kaggle\gemma4_12b_hs_master\` (гейт, `README.md` с механизмом и логом v2),
`kaggle\gemma4_12b_pin_gpu\README.md` (доказательство «пин сломан, GPU-split ни при чём»),
`kaggle\gemma4_12b_debug\` (проверки на `llama-completion`), `out\main_gemma4_12b\README-invalid.md`.

## 23. Обновление llama.cpp: пин против master (шаг 17)

После исправления `<bos>` локально оставлены две полные копии llama.cpp с одним и тем же
исходником нашего инструмента:

| каталог | upstream llama.cpp | назначение |
|---|---|---|
| `llama.cpp-hiddenstates` | `d4cff114c`, 2026-07-03, build 9869 | пин старых прогонов и точного воспроизведения |
| `llama.cpp-hiddenstates-new` | `785322d17`, 2026-11-01 | актуальная локальная сборка для новых прогонов |

Старая копия не удалена и не перезаписана. Master собран с CUDA для RTX 3050; после
явной фиксации метаданных `llama-hidden-states.exe --version` печатает build 12033,
commit `785322d17`. В архивной копии `.git` нет, поэтому до явного
`-DLLAMA_BUILD_COMMIT=785322d17` CMake ошибочно подхватил коммит родительского
репозитория `f6a0815`; это касается только строки provenance, не вычислений.

### 23.1. Быстрые проверки четырёх архитектур

Обе сборки прогнаны на первых 20 строках одного JSONL, `--layers all`, одинаковые флаги.
В текущей пиновой сборке исправление `<bos>` уже есть, поэтому сравнение с шаблоном тоже
измеряет только разницу версии llama.cpp, а не старый дефект токенизации.
`hs-prompt-dump` дал одинаковые отрендеренные длины и token id на пине/master для трёх
шаблонных моделей: Qwen 28/28 токенов (`add_bos=false`), Gemma 23/24 (BOS id 2), Nemotron
32/33 (BOS id 1). Значит, дрейф ниже не объясняется разной токенизацией.

| модель / режим | `l_out` | точка A: медиана `|d|` / норма | cosine A | ответы совпали | метки `filtered_b` |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B Q4, шаблон | 24/24 | 0.17 % | 0.99746 | 15/20 | полный тест ниже |
| Gemma 4 E2B, шаблон + BOS | 35/35 | 0.05 % | 0.99913 | 16/20 | **20/20** |
| Nemotron 3 Nano 4B, шаблон + BOS | **17/42** | 0.03 % | 0.99980 | 18/20 | **20/20** |
| Gemma E2B, `--no-template` | 35/35 | 0.07 % | 0.99795 | **20/20** | — |
| Nemotron, `--no-template` | 17/42 | 0.03 % | 0.99981 | **20/20** | — |
| gpt-oss-20b, готовые prompt/answer | 24/24 | 0.02 % | 0.99977 | 1/1 | — |

Автоопределение неполного `l_out` у Nemotron на master сохранилось: выбраны те же 17
слоёв из 42. На Qwen проверены `-fa off` и чистый CPU (`-ngl 0`): в обоих случаях
расхождение точки A осталось 0.17 %, ответы совпали на 16/20 и 15/20 соответственно.
Значит, причина не в flash-attention и не в CUDA. Между коммитами 2164 изменения,
включая новые тайлинги и порядок накопления квантованных матмулов; дрейф виден уже на
слое 0 и растёт с глубиной. Однострочный state-only smoke-test gpt-oss сохранил все 24
`l_out`, форму `[1, 24, 2880]` и обе позиции; это проверка совместимости архитектуры, не
повтор её полной пробы.

### 23.2. Полная сверка Qwen3.5-0.8B Q4 на 6000 строках

Чтобы проверить не только отдельные ответы, но и итог замороженного протокола, master
прогнан на том же `data/main.jsonl` и тех же флагах, что `out/main_qwen08_q4`. Новый
каталог: `out/main_qwen08_q4_master`; исходный прогон не изменялся.

| | пин `d4cff114c` | master `785322d17` |
|---|---:|---:|
| итог | 6000/6000 ok | 6000/6000 ok |
| время | 731.8 s (8.20 ex/s) | **590.5 s (10.16 ex/s)** |
| `truncated` / retokenize mismatch | 22 / 38 | 27 / 37 |
| strict | 854/5978 = 0.143 | 849/5973 = 0.142 |
| `filtered_b` | 707/5978 = 0.118 | 700/5973 = 0.117 |
| Базовые сигналы на тесте: logprob / энтропия | 0.680 / 0.717 | **0.707 / 0.746** |
| выбранная λ | 1000 | 300 |
| точка / слой | **C / 13** | **C / 13** |
| val AUROC | 0.8838 | 0.8813 |
| test AUROC | 0.8709 [0.840, 0.900] | 0.8657 [0.835, 0.895] |
| test AUPRC | 0.5477 | 0.5404 |
| shuffled / слой 0 C | 0.503 ± 0.064 / 0.716 | 0.510 ± 0.081 / 0.699 |

Парный bootstrap: master минус пин на тесте **−0.0054
[−0.0225, +0.0114]**, на val −0.0023 [−0.0221, +0.0163]. Оба интервала накрывают ноль.
Точка и слой совпали; λ изменилась, но 300 и 1000 на master отличаются по среднему val
AUROC менее чем на 0.001. Кривые по слоям при фиксированной λ сильно согласованы:
корреляция 0.982–0.991 для четырёх λ.

Сверка сырых результатов:

- `pos_a` совпал на **6000/6000** строках: длина промпта одинакова;
- текст ответа совпал на **4503/6000 = 75.0 %**, `n_tokens` и `pos_c` — на 4796/6000;
- метки strict и `filtered_b` совпали на **5836/6000 = 97.3 %**;
- точка A: медиана `|d|` 0.00336 = **0.17 % нормы**, cosine median 0.99756;
- точка C: медиана `|d|` 0.00308 = **0.13 % нормы**, cosine median 0.99832;
- в точке A абсолютная разница растёт от `1.07e-4` на слое 0 до `1.87e-2` на слое 23,
  но относительная после первых слоёв держится около 0.13–0.17 %.

Минимальный cosine точки C не интерпретируется как ошибка раскладки: C относится к
разным ответам на 1497 строках. Для A промпт один и тот же, минимум 0.954, медиана 0.998.

### 23.3. Детерминизм и решение по обновлению

Два одинаковых 20-строчных прогона master дали побайтово одинаковые `hidden_a.npy` и
`hidden_c.npy`, одинаковые ответы и SHA-256. После чисто метаданной перелинковки
(явный commit/build number) третий прогон также совпал побайтово с первым.
Пин пересобран из текущего общего исходника и затем перелинкован с явными
`d4cff114c`/build 9869; оба контрольных прогона 20 строк побайтово совпали с эталоном,
использованным во всех сравнениях выше.

Итог: master **не эквивалентен пину побитово** — численный дрейф меняет формулировку
примерно четверти жадных ответов. Однако для замороженной пробы результат статистически
эквивалентен: та же точка C, тот же слой 13 и ΔAUROC в пределах нуля; метки совпадают
на 97.3 %. Поэтому `llama.cpp-hiddenstates-new` принят как локальная сборка для **новых**
прогонов, а `llama.cpp-hiddenstates` сохранён для точного воспроизведения исторических
результатов. Смешивать состояния двух версий в одном обучении/применении пробы без
отдельной проверки нельзя.

Полный прогон Gemma 4 12B в рамках проверки версии **не запускался**; позднее он выполнен
отдельно на пине с исправлением `<bos>` и описан в §25.

### 23.4. Артефакты и команда сверки

`pipeline/compare_runs.py` сопоставляет строки по `(id, номер вхождения)` (в данных есть
допустимый дубль `bb_956`), берёт индекс массива из `row`, сравнивает A/C, ответы,
позиции, logprobs и метки; `--per-layer` добавляет таблицу по слоям.

```powershell
cd pipeline
..\.venv\Scripts\python.exe compare_runs.py `
  --a out\main_qwen08_q4 --b out\main_qwen08_q4_master --per-layer `
  --out out\equiv\pin_vs_master_qwen08_full.json
```

Артефакты: `out/main_qwen08_q4_master/` (config, `provenance.json`, meta, labels, baseline, probe,
`probe_model.npz`, verify), `out/equiv/pin_vs_master_*.json` (быстрые сверки и полная),
`out/compare_qwen08q4_pin_vs_master_{test,val}.json` (парный bootstrap).

## 24. Серия LiquidAI: LFM2.5 и LFM3 (шаг 18)

Все локальные GGUF из `D:\Lm studio\.lmstudio\models\LiquidAI` проверены на llama.cpp
`785322d17`, build 12033. Протокол признака, разметки, λ и выбора слоя не менялся.

### 24.1. Модели, шаблоны и BOS

| модель | arch | слои × D | GGUF | BOS | режим |
|---|---|---:|---:|---:|---|
| LFM2.5-1.2B-Instruct | `lfm2` | 16 × 2048 | Q4_0, 0.65 ГБ | tokenizer, id 1 | штатный шаблон |
| LFM2.5-1.2B-Thinking | `lfm2` | 16 × 2048 | Q4_0, 0.65 ГБ | tokenizer, id 1 | reasoning 32 + final 64 + replay |
| LFM2.5-2.6B | `lfm2` | 30 × 2048 | Q4_0, 1.48 ГБ | tokenizer | final-prefill + `--no-template` |
| LFM3-1.7B QAD | `lfm3` | 24 × 2048 | QAD-Q4_0, 0.98 ГБ | уже в шаблоне | штатный шаблон |

`hs-prompt-dump` подтвердил токены. У LFM2.5-2.6B шаблон при `thinking=false` всё равно
заканчивался открытым `<think>` и дал 20/20 обрезок. Для него подготовлен
`make_lfm_final_prompt.py`: готовый prompt заканчивается
`<think></think>\nFinal answer:`, запуск идёт с `--no-template`. Лимит 64 не менялся.
Точка A при этом — последний токен `Final answer:`, точка C обычная.

LFM2.5-1.2B-Thinking выбрана намеренно как reasoning-пара к Instruct. В общем
no-thinking протоколе `<think></think>`, `Final answer:`, `Answer:` и другие cue дали
200/200 обрезок. Поэтому для неё зафиксирован отдельный протокол: reasoning budget 32,
final budget 64, принудительный `Final answer:`, stop-rule и replay состояний
(`docs/LFM25-THINKING-PROTOCOL.md`). Полный прогон завершён, результат — §30.

### 24.2. Пилоты и полные прогоны

| модель | пилот 200: trunc / время | полный: trunc / mismatch | время | массивы |
|---|---:|---:|---:|---:|
| LFM2.5-1.2B Instruct | 0 / 9.7 s | 1 / 52 | **299.9 s (20.01 ex/s)** | `[6000,16,2048]` |
| LFM2.5-1.2B Thinking | 0 / 137.2 s* | 0 / 0 | 128.3 s replay (50.18 ex/s) | `[6000,16,2048]` |
| LFM2.5-2.6B final | 8 / 33.7 s | 128 / 34 | 868.4 s (6.91 ex/s) | `[6000,30,2048]` |
| LFM3-1.7B QAD | 79 / 67.2 s | **2509 / 101** | 2090.3 s (2.87 ex/s) | `[6000,24,2048]` |

\* Thinking: 137.2 s — подготовка 200 строк (47.4 s reasoning + 89.8 s final);
replay состояний пилота занял ещё 3.6 s.

Все четыре полных каталога прошли `verify_run.py --full`: 0 ошибок, 0 предупреждений.
У 2.6B дополнительно 10 пустых завершённых ответов. У LFM3 пустых нет, но в 1025
ответах встречается лишний `</think>`; final-cue не помог (12/20 обрезок против 9/20),
поэтому оставлен штатный шаблон. Почему LFM3 игнорирует требование короткого ответа и
часто уходит в самоисправления, экспериментально не доказано; это отдельная аномалия,
не связанная с отдельным reasoning-режимом LFM2.5-Thinking (§30).

Web-проверка официальных материалов дала наиболее вероятное объяснение:

1. Карточка LFM3 прямо предупреждает, что `enable_thinking=false` может работать
   нестабильно, особенно на reasoning-heavy задачах. Это согласуется с лишними
   `</think>` после уже закрытого шаблоном `<think></think>`.
2. Официальный режим — `temperature=0.1`, `top_k=50`, `repeat_penalty=1.1`; значения
   встроены в GGUF. Наш `hs_argmax` — raw greedy без sampler и штрафа повторов.
3. Официальный quick start использует `max_new_tokens=2048`, agentic evaluations —
   1024–8192+; наш лимит 64 очень строг для этой agentic-модели.
4. Версия движка подходит: официальный GGUF требует b11960+, у нас build 12033.
   QAD-Q4_0 официальный и обучен компенсировать потерю точности Q4_0; прямых данных,
   что именно QAD вызывает обрезки, нет.

Итого: наиболее вероятна комбинация sampler mismatch + нестабильного no-thinking +
короткого бюджета. Это пока гипотеза. Контроль на имеющемся GGUF: обычный `llama-cli`
с официальными sampling parameters, тем же pilot/64 и `enable_thinking=false`; модель
повторно скачивать не нужно. Источники: официальные
[model card](https://huggingface.co/LiquidAI/LFM3-1.7B),
[GGUF card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), обсуждения
[#1](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/discussions/1) и
[#6](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/discussions/6).

### 24.3. Разметка, baseline и пробы

| Модель | `filtered_b` | Базовые сигналы на тесте: logprob / энтропия | λ | Точка / слой | Валидационный AUROC | Тестовый AUROC | Тестовый AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| LFM2.5-1.2B | 1064/5999 = 0.177 | 0.750 / 0.765 | 3000 | C / 9 | 0.9008 | **0.8812** [0.856,0.905] | 0.6877 |
| LFM2.5-1.2B Thinking | 1157/5961 = 0.194 | 0.634 / 0.662 | 1000 | C / 9 | 0.8819 | **0.8813** [0.855,0.905] | 0.6491 |
| LFM2.5-2.6B | 2238/5862 = 0.382 | 0.766 / 0.780 | 3000 | C / 17 | 0.9034 | **0.8812** [0.862,0.900] | 0.8145 |
| LFM3-1.7B | 1064/3491 = 0.305 | 0.728 / 0.725 | 1000 | C / 12 | 0.8667 | **0.8608** [0.832,0.889] | 0.7560 |

Контроли shuffled: 0.478 ± 0.068 / 0.480 ± 0.047 / 0.526 ± 0.020 / 0.461 ± 0.031;
слой 0 C: 0.665 / 0.716 / 0.665 / 0.641. Все победители снова около середины глубины:
9/16, 9/16, 17/30, 12/24. Плато: C/8–10 у обоих 1.2B (≈0.005), C/15–20 у 2.6B
(≈0.004), C/11–13 у LFM3 (≈0.005).

LFM3-метрики относятся только к 3491 завершённому ответу. Исключение 41.8% строк,
не завершившихся за 64 токена, создаёт сильную выборочную оговорку; результат нельзя считать
оценкой всего набора 6000 без неё.

### 24.4. Сравнения

- LFM2.5 2.6B против 1.2B: **+0.0006 [-0.0262,+0.0286]** — качество пробы не выросло,
  хотя доля правильных выросла в 2.15 раза.
- LFM2.5 Thinking против Instruct: **+0.0016 [-0.0278,+0.0316]** по AUROC и
  −0.0365 [-0.1019,+0.0282] по AUPRC на 1190 общих test-строках. На val:
  −0.0188 [-0.0471,+0.0084] и −0.0587 [-0.1331,+0.0099].
- 1.2B против Qwen3.5-0.8B Q4: +0.0100 [-0.0212,+0.0401].
- 2.6B против Qwen3.5-2B: −0.0045 [-0.0303,+0.0221].
- LFM3 против LFM2.5-1.2B: −0.0135 [-0.0512,+0.0225]; против 2.6B:
  −0.0218 [-0.0580,+0.0123]; против Qwen3.5-2B: −0.0090 [-0.0421,+0.0235].

Все интервалы накрывают ноль. Как и в Qwen-серии, рост фактической правильности не
обязан улучшать отделимость одним линейным признаком слоя C.

Артефакты: `out/main_lfm25_1p2b_instruct_q4`, `out/main_lfm25_2p6b_q4_final`,
`out/main_lfm3_1p7b_qad_q4`, `out/main_lfm25_1p2b_thinking_r32_q4_v2`; входы
`data/{pilot,main}_lfm25_final.jsonl` и
`data/{pilot,main}_lfm25_1p2b_thinking_r32_q4_v2_final.jsonl`; парные сравнения
Thinking/Instruct — `out/compare_main_lfm25_1p2b_instruct_q4_lfm25_1p2b_thinking_r32_q4_v2_{test,val}.json`.

## 25. Gemma 4 12B: валидный полный прогон (шаг 19)

Kaggle kernel v5, 2 × T4, пин `d4cff114c` с исправлением BOS. Перед main прошли easy8
и пилот 40: easy 7/8 (ошибка `Ballo in Maschera`: Mozart вместо Verdi), пилот 40/40,
0 обрезок, 0 мета-текста и channel leak. Гейт прошёл.

| | значение |
|---|---|
| сессия | 61.1 мин, расход 1.01 GPU-ч (4.98 → 5.99/30) |
| сборка | 1526.5 s |
| main | 6000/6000, 2012.1 s, 2.98 ex/s |
| trunc / mismatch | 21 / 16 |
| массивы | `[6000,48,3840]` f16, по 2109.4 MiB |
| strict / `filtered_b` | 0.574 / **0.572** |
| Базовые сигналы на тесте: logprob / энтропия | 0.813 / **0.826** |
| проверка | `verify_run.py --full --input data/main.jsonl`: 0 failed, 0 warnings |

Пустых ответов нет. Два завершённых ответа содержат `<|channel>thought`; 21 обрезка —
главным образом повторы и самоисправления. Старый каталог без BOS не менялся и остаётся
непригодным.

**Проба 12B посчитана локально 2026-11-04** по явной просьбе пользователя.
Генерация, массивы, разметка и baseline были готовы ещё 2026-11-02.

| | значение |
|---|---|
| λ | 3000 (средний val AUROC по сетке 100/300/1000/3000: 0.7824 / 0.7974 / 0.8091 / 0.8130) |
| точка / слой | C / 28 (`layer_id` 28) |
| train / val / test | 3590 / 1194 / 1195 |
| positives | 2091 / 648 / 678 |
| val AUROC / AUPRC | 0.9162 / 0.9280 |
| test AUROC | **0.9107** [0.8950, 0.9262] |
| test AUPRC | 0.9301 [0.9123, 0.9462] |
| Brier / ECE | 0.1190 / 0.0410 |
| Platt: Brier / ECE | 0.1186 / 0.0344 |
| shuffled test control | 0.5144 ± 0.0398 |
| layer 0 C | val 0.679, test 0.670 |

`probe2` дал побайтово те же `probe_curve.csv` и `probe_scores.csv`. Test 0.911
попадает в общее плато 0.88–0.92: 12B заметно лучше своего entropy baseline 0.826,
но не лучше E4B BOS (0.919).

Артефакты: `out/main_gemma4_12b_v3`; исходная выгрузка сохранена в
`kaggle/gemma4_12b/out/v5` (в git не входит).

## 26. Gemma 4 E4B: эффект исправленного BOS (шаг 20)

Тот же GGUF, что в §21, повторён на master `785322d17` с ведущим BOS. Старый прогон
измерял prompt без BOS; новый `pos_a` во всех 6000 строках больше ровно на один токен.

| | старый без BOS / пин | новый BOS / master |
|---|---:|---:|
| время | 1216.4 s | 1197.1 s |
| trunc / mismatch | 1 / 12 | 2 / 9 |
| strict / `filtered_b` | 0.389 / 0.383 | **0.476 / 0.470** |
| Базовые сигналы на тесте: logprob / энтропия | 0.843 / 0.861 | 0.858 / **0.872** |
| λ / точка / слой | 3000 / C / 21 | 3000 / C / 20 |
| val AUROC | 0.9249 | 0.9139 |
| test AUROC | 0.9312 | **0.9186** [0.903,0.934] |
| test AUPRC | 0.8922 | 0.9084 |

Ответы совпали на 2907/6000 строках, `filtered_b` — на 5140/6000; переходы old=1/new=0:
166, old=0/new=1: 691. Парная ΔAUROC нового относительно старого **−0.0126
[-0.0259,+0.0012]** — интервал накрывает ноль. Формальный слой сдвинулся 21→20, но
область не изменилась: C/19–22 в пределах ≈0.004 val AUROC.

Сравнение объединяет BOS и версию llama.cpp. По Qwen-контролю сама версия меняла 2.7%
меток, здесь — 14.3%; основной эффект связан с prompt/BOS, но строго разложить его без
отдельного полного pin+BOS-прогона нельзя.

Артефакты: `out/main_gemma4e4b_bos_master`, сравнения
`out/compare_gemma4e4b_old_gemma4e4b_bos_{test,val}.json`.

## 27. YandexGPT 5 Lite 8B Instruct (шаг 21)

GGUF Q4_K_M 4.58 ГБ, arch `llama`, 32 слоя, D=4096, `add_bos_token=true`.
`hs-prompt-dump` подтвердил BOS id 1; пилот 200 дал 1 обрезку и 0 пустых ответов.

| | значение |
|---|---|
| полный прогон | 6000/6000, 4 trunc, 77 mismatch |
| время | 1777.7 s, 3.38 ex/s |
| массивы | `[6000,32,4096]` f16 |
| strict / `filtered_b` | 0.569 / **0.568** |
| Базовые сигналы на тесте: logprob / энтропия | 0.749 / 0.770 |
| проба | λ=3000, **C / слой 16** |
| val AUROC | 0.8989 |
| test AUROC / AUPRC | **0.9062** [0.889,0.923] / 0.9177 |
| контроли | shuffled 0.489 ± 0.031; слой 0 C 0.671 |

Ответы короткие, в среднем 13.8 символа; кириллица встретилась в 20 завершённых ответах,
пустых нет. Специальная транслитерация в frozen-разметку не добавлялась. Слои C/14–20
образуют плато ≈0.006 val AUROC.

Парные сравнения на test:

- против Qwen3.5-9B: −0.0109 [-0.0307,+0.0077] — различия нет;
- против Gemma E4B BOS: −0.0125 [-0.0316,+0.0075] — различия нет;
- против gpt-oss-20b: **−0.0195 [-0.0383,−0.0003]** — погранично ниже;
- против LFM2.5-2.6B: +0.0243 [+0.0003,+0.0499]; против LFM1.2:
  +0.0250 [-0.0035,+0.0538].

Yandex отвечает правильно почти как Qwen9B (0.568 против 0.570), но первый токен менее
информативен: entropy baseline 0.770 против 0.877. Поэтому скрытая проба добавляет +0.136
AUROC и закрывает большую часть разрыва.

Артефакты: `out/main_yandexgpt5lite8b_q4`, сравнения `out/compare_*_yandex8b_{test,val}.json`.

## 28. Сводка новых результатов

| модель | `filtered_b` | entropy baseline | probe test AUROC | лучший слой |
|---|---:|---:|---:|---:|
| LFM2.5-1.2B | 0.177 | 0.765 | 0.881 | C/9 |
| LFM2.5-1.2B Thinking | 0.194 | 0.662 | 0.8813 | C/9 |
| LFM2.5-2.6B | 0.382 | 0.780 | 0.881 | C/17 |
| LFM3-1.7B* | 0.305 | 0.725 | 0.861 | C/12 |
| Gemma E4B BOS | 0.470 | 0.872 | 0.919 | C/20 |
| YandexGPT 8B | 0.568 | 0.770 | 0.906 | C/16 |
| Gemma 12B | 0.572 | 0.826 | 0.9107 | C/28 |
| Gemma 26B-A4B | 0.708 | 0.843 | 0.9077 | C/16 |

\* LFM3 — только 3491 завершённая строка. Новый набор подтверждает два прежних вывода:
победивший слой находится около 50–57% глубины, а качество однослойной линейной пробы
выходит на плато около 0.88–0.92, несмотря на большой рост доли правильных ответов.
Thinking-вариант завершён по зафиксированному протоколу (§30): AUROC не отличается от
Instruct, AUPRC ниже при близких base rate. Его `probe2` также совпал побайтово.
Отдельные повторные `probe2*` для остальных новых моделей не запускались: после
завершения Yandex пользователь остановил дальнейшие вычисления. Исключения — Gemma 12B
и LFM2.5-1.2B Thinking: их `probe2` подтвердил побайтовое совпадение кривых и скоров.

## 29. Gemma 4 26B-A4B: Kaggle и локальная проба (шаг 22)

Модель `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (revision
`c099eb48e663fd284577b04978a94ffccb261841`, SHA-256
`f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f`) имеет размер
15.78 GiB и локально в 6 GiB VRAM не помещается. Ядро
`odinodinodin/hs-gemma4-26b-a4b` собирало master `785322d17`, build 12033 и запускало
модель на двух T4 с `-sm layer -ts 1,1 -ngl 99`.

v1 остановился до пилота из-за опечатки `EXPECT` вместо `EXPECTED`; его evidence не
удалено. v2 исправил опечатку, прошёл easy8 7/8, pilot40 и гейт. Результат main:

| | значение |
|---|---|
| main | 6000/6000, 1866.7 s, 3.21 ex/s |
| trunc / mismatch | 32 / 6 |
| массивы | `[6000,30,2816]` f16, по 1,013,760,128 байт (0.944 GiB) |
| Пиковая память GPU | 8859 / 9355 МиБ |
| GPU peak utilization | 75 / 74% |
| strict / `filtered_b` | 0.709 / **0.708** |
| Базовые сигналы на тесте: logprob / энтропия | 0.8385 / **0.8428** |
| проверка | 0 failed, 0 warnings; finite, без нулевых строк и слоёв |

Размер состояний меньше, чем у 12B, несмотря на большее число параметров: у MoE 30
выходных слоёв и D=2816, а параметры экспертов не расширяют остаточный вектор.

Замороженная локальная проба:

| | значение |
|---|---|
| train / val / test | 3578 / 1195 / 1195 |
| positives | 2543 / 835 / 846 |
| средний val AUROC λ=100/300/1000/3000 | 0.7927 / 0.8074 / 0.8168 / 0.8171 |
| выбранная конфигурация | λ=3000, C/16 (`layer_id` 16) |
| val AUROC / AUPRC | 0.9018 / 0.9472 |
| test AUROC | **0.9077** [0.8893, 0.9235] |
| test AUPRC | 0.9576 [0.9468, 0.9666] |
| Brier / ECE | 0.1076 / 0.0296 |
| Platt: Brier / ECE | 0.1067 / 0.0196 |
| shuffled test control | 0.5255 ± 0.0533 |
| layer 0 A / C test | 0.6062 / 0.6457 |

`probe2` воспроизвёл `probe_curve.csv` и `probe_scores.csv` побайтово (SHA-256
`6774ee80…4c40f` и `9cf3cc25…2d221`).

На 1190 общих test-строках 26B относительно 12B имеет ΔAUROC **−0.0026
[-0.0213,+0.0155]**: различия нет. AUPRC выше на +0.0275
[+0.0138,+0.0415], но base rate также вырос с 0.569 до 0.708, поэтому это не означает
лучшего ранжирования по ROC. Правильность выросла 0.572→0.708, а AUROC осталась на
том же плато — ещё одно подтверждение разделения качества ответов и линейной
извлекаемости уверенности.

Артефакты Kaggle: `kaggle/gemma4_26b_a4b/out/v2-retrieved-20261105` (не в git).
Локальный анализ: `pipeline/out/main_gemma4_26b_a4b_udq4km`; парные сравнения:
`pipeline/out/compare_main_gemma4_12b_v3_gemma4_26b_a4b_udq4km_{test,val}.json`.

## 30. LFM2.5-1.2B-Thinking: ограниченный reasoning (шаг 23)

Модель `LFM2.5-1.2B-Thinking-Q4_0.gguf`, arch `lfm2`, 16 слоёв × 2048, тот же master
`785322d17`, build 12033. В no-thinking режиме 64 токена дали 200/200 обрезок, поэтому
протокол зафиксирован отдельно (`docs/LFM25-THINKING-PROTOCOL.md`) и не меняет
λ-сетку, splits, метку `correct_filtered_b`, выбор по val и однократный test.

### 30.1. Выбор reasoning budget

Budget выбирался только на первых 200 строках `train`. Val и test не использовались.
Правило: coverage ≥ 0.95 и effective accuracy не хуже лучшего кандидата более чем на
0.02, затем минимальный budget.

| reasoning | final coverage | `filtered_b` / 200 | reasoning, с |
|---:|---:|---:|---:|
| 32 | 199/200 = 0.995 | 57/200 = 0.285 | 47.9 |
| 64 | 199/200 = 0.995 | 59/200 = 0.295 | 86.7 |
| 128 | 200/200 = 1.000 | 59/200 = 0.295 | 167.6 |
| 256 | 200/200 = 1.000 | 60/200 = 0.300 | 325.7 |

Выбран 32: он проходит coverage-гейт, уступает максимуму 0.015 и примерно в 6.8 раза
быстрее 256. Результат сохранён в `out/lfm25_thinking_budget_selection.json`.

### 30.2. Генерация и replay

1. Штатный шаблон генерирует не более 32 reasoning-токенов raw greedy.
2. Если модель сама выдала `</think>`, всё после первого маркера отбрасывается.
3. Иначе reasoning принудительно закрывается: добавляется ровно `</think>\nFinal answer:`.
4. Из этого контекста генерируется не более 64 final-токенов.
5. Final заканчивается на новой строке, EOG, специальном маркере или возобновлении
   рассуждения по regex `\s+(wait|however|alternatively|but|hmm)\b`.

Состояния считаются отдельным replay-проходом по полному контексту
`prompt + reasoning + </think> + Final answer:` и извлечённому final. Генерация в этом
проходе выключена, поэтому A и C относятся к одним и тем же токенам, что и baseline.
Ни одна из 6000 строк не закрыла reasoning естественно за 32 токена.

Итог final-извлечения: 5961/6000 = 0.9935. Причины остановки: новая строка — 1814,
возобновление рассуждения — 4147, нет stop-сигнала — 39. Эти 39 строк остались с пустым
final и null-меткой; reasoning в разметку не попадал.

### 30.3. Прогон и разметка

| | значение |
|---|---|
| Основной повторный проход | 6000/6000, 0 пропусков, 0 обрезаний, 0 несовпадений повторной токенизации |
| пустые final | 39 (0.65%) |
| время replay | 128.3 s, 50.18 ex/s |
| подготовка reasoning/final | ≈1.11 ч; из них 1002.3 s — возобновлённый reasoning на 4434 строки, 2638.8 s — final на 6000 |
| массивы | `[6000,16,2048]` f16 |
| gate | passed, 0 fails, 1 ожидаемое предупреждение replay-лога |
| verify | 0 failed, 0 warnings |

Разметка: `filtered_b` 1157/5961 = **0.194**; train 742/3574 = 0.208, val 205/1197 =
0.171, test 210/1190 = **0.177**. Strict-правильность 1309/5961 = 0.220 — выше, чем у
Instruct (0.189), при почти том же `filtered_b`.

Baseline первого final-токена: test logprob **0.634** [0.595,0.672], entropy **0.662**
[0.624,0.698]; val 0.573 / 0.621. Это заметно слабее Instruct (0.750 / 0.765).

### 30.4. Проба

| | значение |
|---|---|
| средний val AUROC λ=100/300/1000/3000 | 0.7802 / 0.7939 / **0.7997** / 0.7946 |
| λ | 1000 |
| точка / слой | **C / 9** |
| val AUROC / AUPRC | 0.8819 / 0.6443 |
| test AUROC | **0.8813** [0.8553, 0.9051] |
| test AUPRC | 0.6491 |
| Brier / ECE | 0.0940 / 0.0328 |
| Platt: Brier / ECE | 0.0938 / 0.0261 |
| shuffled test control | 0.480 ± 0.047 |
| layer 0 A / C, val / test | 0.496 / 0.498 и 0.678 / 0.716 |

`probe2` дал побайтово те же `probe_curve.csv` и `probe_scores.csv`. Победитель снова
C/9 — та же точка, что у Instruct; плато C/8–10 в пределах ≈0.005 val AUROC.

### 30.5. Сравнение с Instruct

Общие test-строки: 1190; base rate 0.179 у Instruct и 0.176 у Thinking; метки
различаются на 183 строках. На этих строках AUROC Instruct 0.8797, Thinking 0.8813.

| | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | доля bootstrap, где Thinking > Instruct |
|---|---:|---:|---:|
| test | +0.0016 [−0.0278, +0.0316] | −0.0365 [−0.1019, +0.0282] | 0.552 |
| val | −0.0188 [−0.0471, +0.0084] | −0.0587 [−0.1331, +0.0099] | 0.082 |

Оба интервала накрывают ноль. AUROC Thinking и Instruct практически совпадает, AUPRC
Thinking ниже при близких base rate, то есть ранжирование при том же ROC чуть хуже, но
данных для уверенного различия нет. На val разрыв больше и направлен в ту же сторону;
test этого не подтверждает.

Точка C сопоставима напрямую: это последний содержательный токен ответа. Точка A — нет:
у Thinking она измерена после 32 reasoning-токенов, у Instruct — сразу после
пользовательского промпта. Поэтому таблицы и выводы по A между этими прогонами
не сравниваются.

Артефакты: `out/main_lfm25_1p2b_thinking_r32_q4_v2` (config, meta, labels, baseline,
probe, `probe_model.npz`, verify, gate, `meta.raw.jsonl`), подготовительные каталоги
`out/lfm25_thinking_main_lfm25_1p2b_thinking_r32_q4_v2_{reasoning,reasoning_rest_from_1566,finalgen,protocol}`,
входы `data/{pilot,main}_lfm25_1p2b_thinking_r32_q4_v2_final.jsonl`, сравнения
`out/compare_main_lfm25_1p2b_instruct_q4_lfm25_1p2b_thinking_r32_q4_v2_{test,val}.json`.

## 31. HotpotQA: frozen-перенос Qwen3.5-0.8B (2026-11-09)

**Преимущества над стандартной уверенностью не обнаружено.** Проба ранжирует выше
случайного, но ниже обоих first-token baseline по point estimates; парные интервалы
разностей накрывают ноль. Параметры после просмотра результата не менялись.

### 31.1. Протокол и источник

Источник пробы — `out/main_qwen08_q4/probe_model.npz`: λ=1000, **C / model layer 13**,
1024 координаты, исходные train `mu/sd` и веса. SHA-256
`5e948cd2146d95fef7ad2b66b21c9c5d12fdd3cfc02c250f30fcb81a1ca7088c`.
Target сохраняет только слой 13, его array index = 0. Обучения, перевыбора слоя,
калибровки, поиска или дополнительных модельных verification-проходов нет.

HotpotQA, выборка `dev/distractor`, ревизия Hugging Face
`1908d6afbbead072334abe2965f91bd2709910ab`, 7405 строк. ID-only порядок по
`SHA256(UTF8(f"hotpotqa-qwen08-v1:42:{id}"))`, tie по ID; первые 200 — pilot,
следующие 500 — evaluation, без пересечения и замены вопросов.

Подготовка сначала остановилась на ошибочном ожидании «ровно 10 абзацев». По
решению пользователя источник проверен независимо: официальный dev JSON получен
из web archive на D:, 46 320 117 байт, SHA-256
`4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea`, совпадает с
историческим HF checksum-record до parquet-конвертации. Все поля всех 7405 строк,
порядок документов, заголовки и строки предложений совпали с parquet без
нормализации. В оригинале 60 коротких контекстов; в выбранных pilot/main — 2/7.
Пользователь разрешил продолжить со всеми исходными ID и всем доступным текстом.
Нет удаления distractors, выбора gold-документов или дополнения контекста.

Prepared-каталог `data/hotpotqa_qwen08_v2/`; прежний хеш-префикс `v1` сохранён.
Промпты pilot 231–3345 токенов, evaluation 137–2834; все оставляют 64 answer-токена
при max_len 8192. Штатный `enable_thinking=false` шаблон добавляет уже закрытый
пустой think-блок; reasoning не генерируется. A измерена после полного шаблона,
C — после последнего содержательного токена ответа, без EOG. Определения точек и
порядок проходов не менялись.

Сохранённый `protocol.json` до inference, SHA-256
`f0f1f88cfc277247d97c37f2acf8ec8c0728a7b85a9121e8c9fcbf5d830d0657`, включает ID,
входы, эталоны, токенную диагностику, контрольные суммы модели, пробы, среды исполнения
и кода. Промпт и прогон проверены через раннер. Текст связан хешем входа,
фактическая длина — `pos_a + 1`:
поля `question` и `n_prompt` в C++ metadata не требуются и не добавлялись.

### 31.2. Выполнение и accuracy

Модель — тот же Qwen3.5-0.8B Q4_K_M GGUF, 24 слоя × 1024. Target binary `785322d17`,
сборка 12033; прямой argmax, `max_new_tokens=64`, `max_len=8192`, `batch_rows=1`, `-ngl 99`.

| | pilot | evaluation |
|---|---:|---:|
| generated / captured | 200/200 | 500/500 |
| skipped / empty / truncated | 0 / 0 / 0 | 0 / 0 / 1 |
| retokenize mismatch | 0/200 | 1/500 |
| массив A и C, f16 | `[200,1,1024]` | `[500,1,1024]` |
| время binary | 90.7 s | 348.1 s |
| ex/s | 2.20 | 1.44 |
| Гейт / полная проверка состояний | Пройдены, 0 ошибок/предупреждений | Пройдены, 0 ошибок/предупреждений |
| Официальная EM полного ответа | 59/200 = 0.2950 | 161/500 = 0.3220 |
| Средний F1 ответа | 0.4097 | 0.4286 |

Для всех 500 попыток: EM 0.3220 [0.2840,0.3660], F1 0.4286 [0.3902,0.4682].
Оценивается весь фактический ответ, включая обрыв; нет substring matching или
извлечения удобного final. Source training label остаётся `correct_filtered_b`,
target evaluation label — официальный `hotpot_em`, split только `test`.

Обрыв: row 247, `5add23d05542994734353871`, вопрос о первичной обязанности Austrian
Pinscher и Maremma Sheepdog. Модель потратила 64 токена на описание пород вместо
короткого `to guard`; official EM = 0. Строка сохранена в all-attempt accuracy,
но исключена из ranking. Пустых ответов нет. Все 500 state-векторов конечны.

### 31.3. Одинаковая primary-выборка и frozen scores

499 завершённых непустых ответов, 161 positive, primary coverage 99.8%. C-состояния
и first-token scores валидны; одна общая маска для всех методов. Bootstrap 1000,
seed 42; AUPRC — average precision с группировкой ties.

| Оценка | AUROC [95% ДИ] | AUPRC [95% ДИ] | Правильных среди 250 наиболее уверенных | EM после отбора |
|---|---:|---:|---:|---:|
| Замороженная проба C/13 | 0.6441 [0.5939,0.6975] | 0.4451 [0.3775,0.5305] | 106 | 0.424 |
| Logprob первого токена | 0.6655 [0.6135,0.7115] | 0.4745 [0.4056,0.5571] | 109 | 0.436 |
| Отрицательная энтропия первого токена | 0.6879 [0.6351,0.7348] | 0.4889 [0.4171,0.5753] | 112 | 0.448 |

Отбор 250 ответов — заранее заданные 50%, округлённые вверх от 499 строк (охват 50.1%);
равенства разрешаются исходным порядком строк. Это описательная доля правильных при фиксированном бюджете,
не оптимальный порог и не эффект реальной проверки ответов.

| Проба − базовый сигнал | ΔAUROC [95% ДИ] | ΔAUPRC [95% ДИ] |
|---|---:|---:|
| logprob | −0.0214 [−0.0891,+0.0525] | −0.0294 [−0.1152,+0.0627] |
| Отрицательная энтропия | −0.0438 [−0.1136,+0.0307] | −0.0438 [−0.1341,+0.0507] |

Преимущества frozen-пробы над обоими baseline не подтверждено. При этом интервал
AUROC пробы выше 0.5: некоторый перенос сигнала есть. Тест не доказывает, что
baseline лучше во всей популяции; все парные интервалы включают ноль.

### 31.4. Сохранность и ограничения

Source probe SHA-256 после scoring совпадает с исходной, `w/mu/sd` неизменны.
Target fitting artifacts `probe.*`/`baseline.*` отсутствуют. `transfer_scores.csv`
содержит ровно 500 test-строк; на 499 строках присутствуют все три score, на row 247
все они пусты. Итоговые outputs не переписывались.

Source binary — `3ad2230`, build 37; target — `785322d17`, build 12033. Предыдущий
master-control имел 75.0% answer agreement и 97.3% label agreement. Здесь изменены
датасет/контекст, правило разметки и runtime, поэтому ослабление ranking нельзя
приписать только смене датасета. Сравнение трёх методов на target остаётся парным.
Вывод ограничен Qwen 0.8B Q4 и не обобщается на 14 исследовательских конфигураций
или tool-assisted GAIA. Другие модели и GAIA не запускались.

Артефакты: `out/{pilot,main}_qwen08_q4_hotpotqa_v2`,
`data/hotpotqa_qwen08_v2/protocol.json`, `data/hotpotqa_source_audit_v1.json`.
Итог `transfer.json`, SHA-256
`6b5bb46649d083d5aeb1c2f56b8a0c6b27cbd1e311646ab189ac821a9cda27cd`;
`transfer_scores.csv`, SHA-256
`57a00f562c5f84ab1f38a354a56f828f7dabed66998902220b90abc1498b17bd`.
Подробный frozen-протокол — `docs/HOTPOTQA-TRANSFER.md`, проверка источника —
`docs/HOTPOTQA-SOURCE-AUDIT.md`. Unit suite: 111 tests OK; PowerShell parser и JSON
валидны, doctor без ошибок/предупреждений. Коммит и push не запрашивались.

---

## 32. HotpotQA: Kaggle Qwen 9B / Nemotron, адаптация и Jev (2026-12-03)

Это продолжение локальной серии Qwen 0.8B/2B/4B и Gemma E2B/E4B,
описанной в `docs/HOTPOTQA-LOCAL-SERIES.md`. Новые ответы Qwen3.5-9B и
Nemotron 3 Nano 4B получены в сохранённых приватных Kaggle-версиях
`odinodinodin/hotpotqa-{qwen9b,nemotron4b}-20261203t061141z/1`.
Локальный отказ выделения контекста Qwen 9B на 6 ГиБ сохранён отдельно и не
переименован в успешный прогон. Gemma 12B/26B-A4B имеют отдельные отправленные
версии; при проверке 2026-12-03 обе ещё `QUEUED` и в эти результаты не входят.

### 32.1. Генерация и сохранность

У каждого нового генератора — те же 200 disjoint pilot и 500 main ID, те же
исходные абзацы и эталоны. T4×2, `-ngl 99 -sm layer -ts 1,1`, build 12033,
commit `785322d17`, штатный non-thinking шаблон с проверенным BOS, raw argmax,
64 новых токена и `max_len=8192`. Состояния A/C сохранены отдельным проходом,
один слой выбран исходной TriviaQA-пробой: Qwen C/16, D=4096; Nemotron C/20,
D=3136. Выбора слоя по HotpotQA нет. Main разрешался автономно после пилота,
полных проверок, гейта и консервативного прогноза ≤2 ч. Перед первой парой
была проверена GPU-квота; в её конфигурациях зафиксировано 30 GPU-ч.

| Генератор | Pilot/main, с | Main EM из 500 | Пригодно / 500 | Train/test | λ |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 640,8 / 1572,2 | 311 | 498 | 298/199 | 30 |
| Nemotron 3 Nano 4B | 358,3 / 902,8 | 305 | 499 | 299/199 | 1000 |

Архивы скачаны из сохранённых версий, внешний/внутренний манифесты и SHA-256
каждого файла сверены. Импорт `config/meta/labels/hidden_a/hidden_c/gate/verify`
побайтовый, create-only. Все 200+500 строк и массивы валидны; во всех четырёх
новых каталогах verify: 0 ошибок, 0 предупреждений. Выбранный C/20 у Nemotron
доступен. Модели и ответы не перегенерировались.
Тяжёлые массивы не добавляются в git; оригинальные Kaggle-выходы остаются
источником восстановления. Манифесты, параметры запусков, split и разрешение
pilot→main сохранены отдельно в `pipeline/out/kaggle_hotpotqa_provenance_v1/`.

### 32.2. Фиксированная проба и сравнение

До генерации зафиксированы общие 300 train / 199 test ID и вложенные 240/60
inner-train/validation ID. Применён прежний scratch Newton/IRLS через матрицу
по строкам; λ=30/300/1000 выбирается по val AUROC, затем refit на пригодном train.
Как и в локальной серии, масштабирование оценивается по всем пригодным train ID,
включая inner validation; test не участвует. Два train-ответа Qwen и один Nemotron
исключены по прежнему правилу завершённости, без замены ID. У Qwen λ=30/300
дали одинаковый val AUROC 0,6464; первое значение сетки выигрывает tie. У
Nemotron val максимум при λ=1000: 0,7227. Все 199 test ID пригодны.

Jev оценивал те же готовые ответы по прежнему рецепту: три вопроса, модель
`jev-1.13-free`, без эталонов, оценок проб и имени генератора в API-запросе.
Всего 398 оценок: 42 новых запроса, 356 точных совпадений с кэшем по ID и
SHA-256 всего тела; новых входных токенов 81 076. Каждая оценка сохранена;
после раннего shell timeout клиент был возобновлён и завершён. Исходные
Jev-only `result.json` не переписывались при сравнении с пробой.

| Генератор | Верно /199 до отбора | Адаптированная проба: ошибок/100; AUROC | Замороженная: ошибок/100; AUROC | Jev: ошибок/100; AUROC | Logprob: ошибок/100; AUROC | Negative entropy: ошибок/100; AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 129 | 23; 0,6592 | 30; 0,6068 | 28; 0,5895 | 27; 0,6403 | 27; 0,6433 |
| Nemotron 3 Nano 4B | 122 | 27; 0,6462 | 37; 0,5630 | 33; 0,5664 | 28; 0,6386 | 26; 0,6601 |

Риск — доля `hotpot_em=0` в 100 ответах с наибольшей оценкой; ties по исходной
строке. Метка — официальный whole-answer EM, поэтому она также штрафует
семантически верные несовпадения формулировки. Все методы оцениваются на одних
кандидатах. Замороженная проба использует неизменённые TriviaQA `w/mu/sd`.

| Генератор | Риск Jev − адаптированная проба, п. п. [95% ДИ] | AUROC адаптированной пробы − Jev [95% ДИ] |
|---|---:|---:|
| Qwen3.5-9B | +5 [−4; +15] | +0,0698 [−0,0497; +0,1891] |
| Nemotron 3 Nano 4B | +6 [−3; +15] | +0,0798 [−0,0327; +0,1926] |

Парный percentile bootstrap по вопросам: 1000 повторов, seed 42, условно на
обученных весах, без переобучения внутри повторов и без поправки на множественность.
Все интервалы включают ноль; превосходство и не меньшая эффективность не доказаны.
Точечные оценки новой пары в пользу адаптации против Jev; на Nemotron энтропия
первого токена немного лучше пробы. Проба использует целевые метки при обучении,
Jev и frozen-проба — нет. Вопросы общие между генераторами, поэтому объединять
модель-вопрос пары как независимые наблюдения нельзя.

### 32.3. Артефакты и воспроизведение

- `pipeline/hotpotqa_kaggle_readout.py` — импорт, offline fit, frozen control,
  baseline и парное сравнение; никаких API-запросов или генерации.
- `pipeline/out/hotpotqa_kaggle_readouts_v1/{qwen9b,nemotron4b}/` — протокол,
  `adapted_model.npz`, `test_scores.csv`, `result.json`.
- `pipeline/out/jev_hotpot_kaggle_comparison_v1/{qwen9b,nemotron4b}/` — отдельные
  `protocol.json`, `paired_scores.json`, `result.json` с интервалами.
- `pipeline/out/jev_hotpot_kaggle_v1/` — неизменённые первичные оценки Jev.
- `scripts/build_runs.py` — provenance двух pilot и двух main; `RUNS.json`
  пересобран из артефактов. Статус `separate_frozen_and_adapted_readout` отделяет
  эту серию от замороженного TriviaQA-протокола и старого transfer-формата.
- `pipeline/tests/test_hotpotqa_kaggle_readout.py` проверяет неизменность split,
  отсутствие пересечения train/test, воспроизводимость всех пяти метрик и
  интервалов, соответствие исходным оценкам Jev без ключа API и `.npy`.

Подробный протокол — `docs/HOTPOTQA-KAGGLE-JEV.md`; сводная таблица всех моделей —
README §9.8/9.10 и `docs/HOTPOTQA-LOCAL-SERIES.md`.

Проверки: 137 unit-тестов OK; `build_runs.py --check` — current,
`check_state.py` и `doctor.py` — 0 ошибок и 0 предупреждений; JSON и PowerShell
синтаксически валидны. Независимый повторный fit дал точное совпадение `w/mu/sd`
для обеих моделей; отдельный `determinism_validation.json` фиксирует это,
исходные веса и scores не переписывались.

## 33. HotpotQA: Gemma 4 12B, пробы и Jev (2026-12-04)

Успешная сохранённая версия — `odinodinodin/hotpotqa-gemma12b-20261203t121026z/1`.
Пилот: 200/200, EM 127; основной прогон: 500/500, EM 313, 2161.56 с.
Оба гейта пройдены, полные проверки дали 0 ошибок и предупреждений. Все файлы
итогового ZIP проверены по SHA-256 и импортированы без изменения. Прогон
зарегистрирован в `RUNS.json` отдельно от канонической TriviaQA-серии.

Все 500 ответов пригодны для анализа. Признак C/28, D=3840 выбран исходной
TriviaQA-пробой до генерации. Фиксированные 300/199 train/test ID, внутренние
240/60 ID, сетка λ=30/300/1000 и стандартизация совпадают с предыдущей серией.
Один основной ID не входит в фиксированное разбиение. Стандартизация использует
все 300 train ID, включая внутреннюю валидацию; test не участвует в выборе λ
или обучении. Val AUROC: 0.70514 / 0.70629 / 0.70743; выбрано λ=1000 с refit
на всех train ID. Повторное обучение точно воспроизвело веса, `mu/sd` и test scores.

Jev оценил те же 199 готовых тестовых ответов: 29 новых запросов, 170 точных
совпадений с кэшем, 54 262 новых входных токена. После HTTP 502 сбор возобновлён
без потери сохранённых оценок; offline-проверка воспроизвела исходный отчёт.
Эталоны, метки, имя генератора и оценки проб в API не передавались.

| Метод | Ошибок из 100 выбранных | AUROC |
|---|---:|---:|
| Адаптированная проба | 20 | 0.72942 |
| Замороженная TriviaQA-проба | 28 | 0.57734 |
| Jev | 28 | 0.56835 |
| Logprob первого токена | 19 | 0.66621 |
| Отрицательная энтропия первого токена | 19 | 0.66599 |

На тесте 132/199 правильных по EM. Парная разность риска Jev − адаптация:
**+8 п. п. [95% ДИ +1; +18]**; AUROC адаптация − Jev:
**+0.16107 [+0.05897; +0.27390]**. Оба интервала исключают ноль при 1000
повторах бутстрэпа по вопросам (seed 42), условно на обученных весах, без refit
и поправки на множественность. Это отдельное сравнение с целевым обучением
пробы; Jev целевых меток не использует. Общего превосходства пробы нет:
оба first-token baseline дали на одну ошибку меньше при отборе 100 ответов.
Парные интервалы для этих двух сравнений не рассчитывались.

Исторический исходный GGUF 12B не сохранился и не был закреплён хешем;
совпадение с точной закреплённой целевой моделью не доказано. Ограничение
сохраняется при интерпретации frozen-переноса.

Артефакты: `pipeline/out/hotpotqa_kaggle_readouts_v1/gemma12b/` (веса,
протокол, оценки, детерминизм), `pipeline/out/jev_hotpot_kaggle_comparison_v1/gemma12b/`
(парные оценки пяти методов и интервалы), `pipeline/out/jev_hotpot_kaggle_v1/gemma12b/`
(неизменённый исходный отчёт Jev). Подробнее — `docs/HOTPOTQA-KAGGLE-JEV.md`.

Проверки: 141 модульный тест прошёл; реестр актуален, `check_state.py` и
`doctor.py` дали 0 ошибок и 0 предупреждений. Тест парного сравнения воспроизводит
все пять метрик и интервалы для Gemma 12B без сетевых обращений и массивов.

## YandexGPT 5 Lite 8B: HotpotQA, Jev и адаптация, 2026-12-04

Успешная версия `odinodinodin/hotpotqa-yandex8b-20261204t053221z/1`:
пилот 200/200, EM 110, 613.56 с; main 500/500, EM 254, 1533.13 с,
один обрезанный ответ. Проверены все 43 файла манифеста ZIP, A/C, метки,
позиции и гейты; verify 0 ошибок/предупреждений. SHA-256 и размер GGUF
совпали с исходной локальной моделью. Среда llama.cpp отличается.

Слой C/16, D=4096 определён исходной TriviaQA-пробой. Пригодны 499 main строк,
299 фиксированных train и все 199 test; один основной ID вне разбиения.
Прежние внутренние ID и λ=30/300/1000 сохранены; непригодная обучающая строка
исключена без замены. Стандартизация по всему пригодному target-train включает
внутреннюю валидацию, test не используется. Выбрано λ=30; refit и повторное
обучение точно воспроизвели веса, стандартизацию и test scores.

Jev собран одним последовательным клиентом: 199 новых успешных запросов,
382 821 входной токен, совпадений с кэшем нет. После HTTP 502 сбор продолжался
с сохранённых оценок. На тесте EM 101/199.

| Метод | Ошибок из 100 принятых | AUROC |
|---|---:|---:|
| Адаптированная проба | 33 | 0.73469 |
| Замороженная проба | 41 | 0.62467 |
| Jev | 40 | 0.63634 |
| Logprob первого токена | 39 | 0.59335 |
| Отрицательная энтропия первого токена | 39 | 0.59295 |

Разность риска Jev − проба +7 п. п. [95% ДИ −4.025; +16]; разность AUROC
проба − Jev +0.09835 [−0.00151; +0.21080]. Условный парный бутстрэп:
1000 повторов, seed 42, без refit и поправки на множественность. Оба интервала
включают ноль; преимущество не установлено. Проба обучена на целевых метках.
Проверка сравнений пяти методов и бутстрэпа расширена на YandexGPT.
Артефакты и ограничения — `docs/HOTPOTQA-KAGGLE-JEV.md`.

По просьбе пользователя отправлен gpt-oss-20b:
`odinodinodin/hotpotqa-gptoss20b-20261204t070651z/1`, первоначально `QUEUED`.
Закреплённый MXFP4 GGUF совпал с локальным исходным SHA-256; Harmony `final`,
одна инструкция, `--no-template`, `-ngl 11`, `--batch-rows 8`, C/16, D=2880.
Сессия 9000 с, до 5 GPU-ч; перед отправкой квота 23.72 GPU-ч, резерв Gemma 26B
18 GPU-ч, суммарный консервативный максимум 23 GPU-ч. Пилот, гейты и прогноз
в оставшееся время с резервом сохранения обязательны; отдельного лимита main
в два часа нет. План и фактически отправленный скрипт сохранены в
`kaggle/hotpotqa_pair/submissions/20261204T070651Z/`.

При завершении анализа YandexGPT проверены скачанные выходы Gemma 26B
`odinodinodin/hotpotqa-gemma26b-20261204t053221z/1`: `SUCCESS.json`, все
43 файла манифеста, оба гейта, verify без ошибок и полные конечные ненулевые
A/C. Пилот 200/200, EM 128, 1250.82 с; main 500/500, EM 307, 3001.32 с,
четыре обрезанных ответа. Формы `[200,1,2816]` и `[500,1,2816]`.
Это проверка генерации; Jev и адаптация Gemma 26B ещё не рассчитывались.

## Четыре модели принятия решений на HotpotQA, 2026-12-15

Прогон выполнен на Kaggle по тем же 199 тестовым ID, что и сравнение с Jev
(193 у `lfm12bthinking`, 198 у `lfm26b`): вопрос, абзацы, ответ генератора и
требование к ответу совпадают с запросом к Jev, `request_sha256` проверен для
13 генераторов. Эталон `hotpot_em` в запросы не передавался. Проверялись
Liquid AI d1-omni-600M (Q8_0), T-Decision-1-0.8B и T-Decision-1-4B (Q4_K_M),
Cloudflare Clef 27B (Q4_K_M); `mmproj` не использовался. Все четыре файла GGUF
совпали по SHA-256 с LFS oid Hugging Face.

Оценка уверенности — `1 - answerable` при `declines >= 0.5`, иначе `supported`.
Риск — доля ошибок среди `ceil(n/2)` самых уверенных строк, при равенстве выше
идёт меньший `row`; AUROC считается по `hotpot_em = 1`. Интервалы — парный
бутстрэп по вопросам, 1000 повторов, seed 42.

d1 и Clef работали на сборке 12033 (`785322d17`). Обе T-Decision не загрузили
веса на 12033: сервер ожидал `blk.0.ssm_beta.weight`, в заголовках лежит
объединённый `blk.0.ssm_beta_alpha.weight`. Повтор выполнен на рекомендованной
авторами сборке 12695 (`4c92c5bfb`); неудачные попытки в метрики не вошли.
Отклонение сборки касается только двух моделей T-Decision.

Все четыре модели обработали по 2779 строк: 56 наборов, 11 116 оценок,
0 неразрешённых ошибок. Kaggle списал 10,849 GPU-часа при прогнозе 10,668
и лимите 14. Число генераторов из 13 общих с адаптированной пробой, где проба
лучше по парному интервалу (у `qwen08` есть только замороженная проба):

| Модель | AUROC выше у пробы | Риск ниже у пробы |
|---|---:|---:|
| Liquid d1-omni-600M | 13 | 11 |
| T-Decision-0.8B | 12 | 8 |
| T-Decision-4B | 3 | 2 |
| Clef 27B | 4 | 4 |

Суммарно по 52 сравнениям с адаптированной пробой: AUROC — 32 лучше у пробы,
20 интервалов включают ноль, 0 лучше у модели; риск — 25 / 27 / 0. Ни одна
decision-модель не получила преимущества над адаптированной пробой. Против
замороженной пробы T-Decision-4B лучше на 5 генераторах, Clef — на 4; Liquid
и T-Decision-0.8B хуже на 5 и 7. Против Jev единственное преимущество —
T-Decision-4B на `nemotron4b`: Δ AUROC +0,0790 [+0,0156, +0,1427]; по риску
интервал включает ноль. У Clef против Jev все интервалы включают ноль.

Главная оговорка: decision-модели работают zero-shot, а адаптированная проба
обучена на 300 размеченных target-строках. Основное честное сравнение — с
замороженной пробой. Поправка на множественность не применялась, поэтому
отдельные преимущества пробы не являются независимыми подтверждениями.

Проверка `python pipeline/audit_decision_models.py` не использует
`result.json` и `comparison.json` как источник: она заново считает все 56
наборов и 264 парных сравнения из `scores.jsonl`, пересчитывает 66
baseline-контролей, проверяет 183 SHA-256 по `manifest.json`, правило `accept`,
уникальность ID и выравнивание `row`/`hotpot_em` с baseline. Расхождений
с опубликованными числами нет при допуске 1e-9.

Артефакты: `results/decision-models-hotpotqa-2612131924/` (отчёт, манифест,
`scores.jsonl`, `result.json`, `serving.json`), `pipeline/audit_decision_models.py`,
`pipeline/build_decision_inputs.py`, `kaggle/decision_models/` (оркестратор,
воркер, адаптер и 16 заданий Kaggle). Пересобранные из публичных артефактов входы
совпали по SHA-256 со всеми 14 хешами, закреплёнными в заданиях Kaggle.
Протокол и ограничения — `docs/DECISION-MODELS-HOTPOTQA.md`.
