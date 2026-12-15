"""Независимая сверка результатов decision-моделей на HotpotQA.

Скрипт заново считает AUROC, риск верхней половины, парные разности и их 95%
интервалы из сохранённых `scores.jsonl` и baseline-файлов репозитория. Значения
из `result.json` и `comparison.json` не используются как источник, а только
сравниваются с пересчётом. Дополнительно проверяются SHA-256 файлов
результатов по `manifest.json`, правило `accept`, порядок и метки строк.

Запуск:
    python pipeline/audit_decision_models.py
    python pipeline/audit_decision_models.py --quiet

Код выходит с ненулевым статусом при любом расхождении.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from baseline import auroc
from jev_hotpot_pilot import measure, paired_deltas


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = HERE / 'out'
RESULTS = ROOT / 'results/decision-models-hotpotqa-2612131924'

MODELS = ('d1', 'td08', 'td4', 'clef')
GENERATORS = (
    'gemma12b', 'gemma26b', 'gemmae2b', 'gemmae4b', 'gptoss20b',
    'lfm12b', 'lfm12bthinking', 'lfm26b', 'nemotron4b',
    'qwen08', 'qwen2b', 'qwen4b', 'qwen9b', 'yandex8b',
)
EXPECTED_N = {'lfm12bthinking': 193, 'lfm26b': 198}
TOL = 1e-9

# Опубликованные в FINAL.md и README.md счётчики: проба лучше / включает ноль / проба хуже.
PUBLISHED = {
    ('adapted', 'auroc'): (32, 20, 0),
    ('adapted', 'risk'): (25, 27, 0),
    ('frozen', 'auroc'): (12, 35, 9),
    ('jev', 'auroc'): (18, 33, 1),
}
# Для qwen08 адаптированной пробы нет, поэтому 13 сравнений на модель.
PUBLISHED_ADAPTED_BETTER = {
    'd1': (13, 11),
    'td08': (12, 8),
    'td4': (3, 2),
    'clef': (4, 4),
}


class AuditError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def check_manifest():
    manifest = read_json(RESULTS / 'manifest.json')
    prefix = 'results/decision-models-hotpotqa-2612131924/'
    checked = 0
    for name, expected in manifest['sha256'].items():
        if not name.startswith(prefix):
            continue
        path = ROOT / name
        require(path.is_file(), f'нет файла из манифеста: {name}')
        require(sha256(path) == expected, f'SHA-256 не совпал: {name}')
        checked += 1
    require(checked == 183, f'в манифесте {checked} файлов результатов, ожидалось 183')
    return manifest


def baselines(gen, inputs):
    """Повторяет выбор baseline-контролей из analyze.py, сверяя выравнивание по id."""
    kaggle = BASE / 'jev_hotpot_kaggle_comparison_v1' / gen
    if gen == 'qwen08':
        run = BASE / 'main_qwen08_q4_hotpotqa_v2'
        scores = run / 'transfer_scores.csv'
        require(sha256(scores) == read_json(run / 'transfer.json')['scores']['sha256'],
                'transfer_scores.csv не совпал с transfer.json')
        rows = list(csv.DictReader(scores.open(encoding='utf-8', newline='')))
        keys = {'frozen': 'frozen_probe_logit'}
    elif kaggle.exists():
        rows = read_json(kaggle / 'paired_scores.json')
        keys = {name[:-len('_score')]: name for name in rows[0] if name.endswith('_score')}
    else:
        rows = read_json(BASE / 'jev_hotpot_series_v1' / gen / 'paired_scores.json')
        keys = {'adapted': 'adapted_probe_logit', 'frozen': 'frozen_probe_logit',
                'jev': 'jev_accept_score', 'logprob': 'lp', 'negative_entropy': 'ne'}
        meta = {row['id']: row for row in read_jsonl(BASE / f'main_{gen}_hotpotqa_series_v1/meta.jsonl')}
        for row in rows:
            record = meta[row['id']]
            require(record['row'] == row['row'], f'{gen}: row расходится с meta.jsonl')
            row.update(lp=record['logprobs'][0], ne=-record['entropies'][0])

    by_id = {row['id']: row for row in rows}
    require(len(by_id) == len(rows), f'{gen}: повторяющиеся id в baseline')
    ordered = [by_id[item['id']] for item in inputs]
    for item, row in zip(inputs, ordered):
        require(int(row['row']) == item['row'] and int(row['hotpot_em']) == item['hotpot_em'],
                f'{gen}: baseline не выровнен по id {item["id"]}')
    return {name: np.array([float(row[column]) for row in ordered]) for name, column in keys.items()}


def close(actual, expected, where):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f'{where}: набор ключей')
        for key in expected:
            close(actual[key], expected[key], f'{where}.{key}')
        return
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f'{where}: длина списка')
        for index, value in enumerate(expected):
            close(actual[index], value, f'{where}[{index}]')
        return
    if isinstance(expected, float) or isinstance(actual, float):
        require(abs(float(actual) - float(expected)) <= TOL,
                f'{where}: {actual!r} != {expected!r}')
        return
    require(actual == expected, f'{where}: {actual!r} != {expected!r}')


def outcome(interval, higher_is_better):
    low, high = interval
    if low <= 0 <= high:
        return 'zero'
    if higher_is_better:
        return 'better' if low > 0 else 'worse'
    return 'better' if high < 0 else 'worse'


def load_inputs(model, gen):
    path = RESULTS / model / gen / 'scores.jsonl'
    rows = read_jsonl(path)
    n = EXPECTED_N.get(gen, 199)
    require(len(rows) == n, f'{model}/{gen}: {len(rows)} строк, ожидалось {n}')
    ids = [row['id'] for row in rows]
    require(len(set(ids)) == n, f'{model}/{gen}: повторяющиеся id')
    for row in rows:
        require(row['error'] is None, f'{model}/{gen}: строка с ошибкой {row["id"]}')
        for key in ('answerable', 'declines', 'supported', 'accept'):
            value = row[key]
            require(type(value) in (int, float) and 0 <= value <= 1,
                    f'{model}/{gen}: {key} вне [0, 1] у {row["id"]}')
        expected = 1 - row['answerable'] if row['declines'] >= 0.5 else row['supported']
        require(abs(row['accept'] - expected) <= 1e-12,
                f'{model}/{gen}: нарушено правило accept у {row["id"]}')
    return rows, np.array([row['hotpot_em'] for row in rows]), np.array([row['row'] for row in rows])


def compare(gen, rows, y, original, controls):
    scores = np.array([row['accept'] for row in rows])
    result = {'generator': gen, 'n': len(rows), 'em_correct': int(y.sum()),
              **measure(y, scores, original), 'paired': {}}
    for name, values in controls.items():
        deltas = paired_deltas(y, scores, values, original)
        result['paired'][name] = {
            'baseline': measure(y, values, original),
            'auroc_delta': deltas['auroc_adapted_minus_jev'],
            'auroc_ci95': deltas['auroc_delta_ci95'],
            'risk_delta': -deltas['risk_jev_minus_adapted'],
            'risk_ci95': [-value for value in reversed(deltas['risk_delta_ci95'])],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    say = (lambda *parts: None) if args.quiet else print

    try:
        manifest = check_manifest()
        comparison = read_json(RESULTS / 'comparison.json')
        recorded_controls = read_json(RESULTS / 'controls.json')
        require(comparison['results'].keys() == set(MODELS), 'неожиданный набор моделей')

        controls = {}
        reference = {}
        for gen in GENERATORS:
            inputs, y, original = load_inputs(MODELS[0], gen)
            reference[gen] = {row['id']: (row['row'], row['hotpot_em']) for row in inputs}
            controls[gen] = baselines(gen, inputs)
            recomputed = {name: measure(y, values, original) for name, values in controls[gen].items()}
            close(recomputed, recorded_controls[gen], f'controls/{gen}')
            say(f'controls {gen}: {len(recomputed)} методов совпали')

        counts = {key: {'better': 0, 'zero': 0, 'worse': 0} for key in PUBLISHED}
        adapted_better = {model: [0, 0] for model in MODELS}
        for model in MODELS:
            spec = manifest['models'][model]
            serving = read_json(RESULTS / model / 'serving.json')
            require(serving['errors'] == 0, f'{model}: ошибки в serving.json')
            require(serving['n'] == 2779, f'{model}: обработано {serving["n"]} строк')
            for job in serving['runs'].values():
                require(job.get('sha256') == spec[-1], f'{model}: SHA-256 весов в журнале')
                require(job['errors'] == 0, f'{model}: ошибки в запуске')
            for gen in GENERATORS:
                rows, y, original = load_inputs(model, gen)
                require({row['id']: (row['row'], row['hotpot_em']) for row in rows} == reference[gen],
                        f'{model}/{gen}: строки не совпадают с эталонным набором по id')
                replay = compare(gen, rows, y, original, controls[gen])
                close(replay, read_json(RESULTS / model / gen / 'result.json'), f'{model}/{gen}/result.json')
                close(replay, comparison['results'][model][gen], f'{model}/{gen}/comparison.json')
                for name, pair in replay['paired'].items():
                    key = (name, 'auroc')
                    if key in counts:
                        # Разность записана как оценка модели минус контроль; проба лучше при Δ < 0.
                        counts[key][outcome(pair['auroc_ci95'], False)] += 1
                    key = (name, 'risk')
                    if key in counts:
                        # Проба лучше, когда её риск ниже, то есть Δ риска модели больше нуля.
                        counts[key][outcome(pair['risk_ci95'], True)] += 1
                    if name == 'adapted':
                        adapted_better[model][0] += outcome(pair['auroc_ci95'], False) == 'better'
                        adapted_better[model][1] += outcome(pair['risk_ci95'], True) == 'better'
            say(f'{model}: 14 наборов совпали')

        for key, expected in PUBLISHED.items():
            got = counts[key]
            actual = (got['better'], got['zero'], got['worse'])
            require(actual == expected, f'счётчик {key}: {actual} != {expected}')
        for model, expected in PUBLISHED_ADAPTED_BETTER.items():
            actual = tuple(adapted_better[model])
            require(actual == expected, f'преимущества пробы для {model}: {actual} != {expected}')

        say('')
        say('Сводка парных сравнений (лучше / включает 0 / хуже):')
        for (name, metric), expected in PUBLISHED.items():
            say(f'  {name:8s} {metric:5s} {expected[0]:2d} / {expected[1]:2d} / {expected[2]:2d}')
        say('Проба лучше decision-модели (AUROC / риск) на 13 общих генераторах:')
        for model in MODELS:
            say(f'  {model:5s} {adapted_better[model][0]:2d} / {adapted_better[model][1]:2d}')
        say('')
        say('Сверка завершена: 183 SHA-256, 56 наборов, 264 парных сравнения.')
        return 0
    except AuditError as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
