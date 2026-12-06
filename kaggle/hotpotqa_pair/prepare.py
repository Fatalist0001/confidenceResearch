"""Build isolated private Kaggle inputs and one or two autonomous HotpotQA kernels.

No API mutation here. Submit with remote.py only after reviewing the payload.
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILD = HERE / '_build'
MODELS = {
    'lfm12b': {
        'repo': 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF',
        'file': 'LFM2.5-1.2B-Instruct-Q4_0.gguf',
        'revision': '8ed288026e23958ad9dfa92d53ed773a8eee7125',
        'sha256': '2ea801949d760cdf1a2cc04a54262c22c3c0c54f0769d57760c9adeb0e59233f',
        'bytes': 695751488, 'source_run': 'main_lfm25_1p2b_instruct_q4',
        'layer': 9, 'width': 2048, 'n_layers': 16, 'add_bos': True, 'first_token': 1,
        'gpu_layers': 99, 'session_hours': 2,
        'model_provenance': 'Размер и SHA-256 совпали с исходным локальным GGUF; BOS проверен локальным prompt dump.',
    },
    'lfm12bthinking': {
        'repo': 'LiquidAI/LFM2.5-1.2B-Thinking-GGUF',
        'file': 'LFM2.5-1.2B-Thinking-Q4_0.gguf',
        'revision': 'b71945805f7d4d87dabd73e26098d44bcad6c35f',
        'sha256': 'b7739ac36c81bb412f93127e5c3ec3af636bd52ef656ea8c4a88289bf9df5608',
        'bytes': 695755392, 'source_run': 'main_lfm25_1p2b_thinking_r32_q4_v2',
        'layer': 9, 'width': 2048, 'n_layers': 16, 'add_bos': True, 'first_token': 1,
        'gpu_layers': 99, 'session_hours': 3, 'thinking_protocol': True,
        'model_provenance': 'Размер и SHA-256 совпали с исходным локальным GGUF; фиксированный reasoning 32 / final 64 / replay, A после reasoning.',
    },
    'lfm26b': {
        'repo': 'LiquidAI/LFM2.5-2.6B-GGUF',
        'file': 'LFM2.5-2.6B-Q4_0.gguf',
        'revision': 'e7caca5d835a3901a8e0d63e94009429bafafdfc',
        'sha256': 'e1a61bf937bc60726e18626e97f7ee9bfd2574d95744c2ed909de98b78006fbe',
        'bytes': 1593894912, 'source_run': 'main_lfm25_2p6b_q4_final',
        'layer': 17, 'width': 2048, 'n_layers': 30, 'add_bos': True, 'first_token': 124894,
        'gpu_layers': 99, 'session_hours': 2, 'no_template': True,
        'prompt_builder': 'lfm_final',
        'model_provenance': 'Размер и SHA-256 совпали с локальным GGUF исходного прогона; тот же commit/build llama.cpp, среда Kaggle отличается.',
    },
    'gptoss20b': {
        'repo': 'lmstudio-community/gpt-oss-20b-GGUF',
        'file': 'gpt-oss-20b-MXFP4.gguf',
        'revision': '21f8a86825e36be34d24601e6d5ab45e2d366f4b',
        'sha256': '65d06d31a3977d553cb3af137b5c26b5f1e9297a6aaa29ae7caa98788cde53ab',
        'bytes': 12109565632, 'source_run': 'main_gptoss20b_v2',
        'layer': 16, 'width': 2880, 'n_layers': 24, 'add_bos': False, 'first_token': 200006,
        'gpu_layers': 11, 'session_hours': 2.5, 'no_template': True, 'batch_rows': 8,
        'context_size': 65536,
        'prompt_date': '2026-10-21',
        'model_provenance': 'Размер и SHA-256 совпали с локальным GGUF исходного прогона; среда llama.cpp отличается.',
    },
    'qwen9b': {
        'repo': 'unsloth/Qwen3.5-9B-GGUF',
        'file': 'Qwen3.5-9B-Q4_K_M.gguf',
        'revision': '3885219b6810b007914f3a7950a8d1b469d598a5',
        'sha256': '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8',
        'bytes': 5680522464, 'source_run': 'main_qwen35_9b_q4',
        'layer': 16, 'width': 4096, 'n_layers': 32, 'add_bos': False, 'first_token': 248045,
    },
    'nemotron4b': {
        'repo': 'lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF',
        'file': 'NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf',
        'revision': 'f4732c3cd1c961777138b226030e6c17f6f7db84',
        'sha256': '083af225449463dd7c38bebc888f9dcad187b834d8b15e08c297dda37c968b50',
        'bytes': 2837072896, 'source_run': 'main_nemotron3nano4b_v2',
        'layer': 20, 'width': 3136, 'n_layers': 42, 'add_bos': True, 'first_token': 1,
    },
    'gemma12b': {
        'repo': 'unsloth/gemma-4-12b-it-GGUF',
        'file': 'gemma-4-12b-it-Q4_K_M.gguf',
        'revision': 'fc034cfff751157913579611efad8462ac1be606',
        'sha256': '0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42',
        'bytes': 7121861440, 'source_run': 'main_gemma4_12b_v3',
        'layer': 28, 'width': 3840, 'n_layers': 48, 'add_bos': True, 'first_token': 2,
        'model_provenance': 'Historical Kaggle model was not retained locally or hash-pinned; same repository/filename, pinned here to its latest revision, dated 2026-07-17, preceding the source run. Target download is hash-verified. Source llama.cpp differs.',
    },
    'gemma26b': {
        'repo': 'unsloth/gemma-4-26B-A4B-it-GGUF',
        'file': 'gemma-4-26B-A4B-it-UD-Q4_K_M.gguf',
        'revision': 'c099eb48e663fd284577b04978a94ffccb261841',
        'sha256': 'f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f',
        'bytes': 16947541728, 'source_run': 'main_gemma4_26b_a4b_udq4km',
        'layer': 16, 'width': 2816, 'n_layers': 30, 'add_bos': True, 'first_token': 2,
        'gpu_layers': 18, 'session_hours': 9,
        'model_provenance': 'Exact HF revision, size and SHA-256 inherited from the canonical Kaggle 26B-A4B source run.',
    },
    'yandex8b': {
        'repo': 'yandex/YandexGPT-5-Lite-8B-instruct-GGUF',
        'file': 'YandexGPT-5-Lite-8B-instruct-Q4_K_M.gguf',
        'revision': '9fe287d2f512503046bb008aed350f2b4bbb903d',
        'sha256': 'd9ff5b826f20fbcc2f898f9f2349ac21241579f8fbb79cd32148a333623ba228',
        'bytes': 4920741184, 'source_run': 'main_yandexgpt5lite8b_q4',
        'layer': 16, 'width': 4096, 'n_layers': 32, 'add_bos': True, 'first_token': 1,
        'gpu_layers': 99, 'session_hours': 3,
        'model_provenance': 'Ревизия HF, размер и SHA-256 сверены с локальным GGUF канонического исходного прогона.',
    },
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def prepare(names=('qwen9b', 'nemotron4b'), quota_hours=30.0, reserved_gpu_hours=0.0):
    if not 1 <= len(names) <= 2 or len(set(names)) != len(names) or not set(names) <= set(MODELS):
        raise ValueError('choose one or two distinct supported models')
    selected = {name: MODELS[name] for name in names}
    gpu_hours = 2 * sum(m.get('session_hours', 4) for m in selected.values())
    if reserved_gpu_hours < 0 or quota_hours < gpu_hours + reserved_gpu_hours:
        raise ValueError(f'quota must cover the conservative {gpu_hours + reserved_gpu_hours:g} GPU-hour session envelope')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = BUILD / stamp
    out.mkdir(parents=True, exist_ok=False)
    ds = out / 'dataset'
    ds.mkdir()
    anchor = json.loads((ROOT / 'pipeline/data/hotpotqa_qwen08_v2/protocol.json').read_bytes())
    assert sha(ROOT / 'pipeline/data/hotpotqa_qwen08_v2/protocol.json') == 'f0f1f88cfc277247d97c37f2acf8ec8c0728a7b85a9121e8c9fcbf5d830d0657'
    sources = {
        'hidden-states.cpp': ROOT / 'llama.cpp-hiddenstates-new/examples/hidden-states/hidden-states.cpp',
        'hidden-states-CMakeLists.txt': ROOT / 'llama.cpp-hiddenstates-new/examples/hidden-states/CMakeLists.txt',
        'prompt_dump.cpp': ROOT / 'llama.cpp-hiddenstates-new/examples/hidden-states/prompt_dump.cpp',
        'examples-CMakeLists.txt': ROOT / 'llama.cpp-hiddenstates-new/examples/CMakeLists.txt',
        'anchor-protocol.json': ROOT / 'pipeline/data/hotpotqa_qwen08_v2/protocol.json',
        'split-reference.json': ROOT / 'pipeline/out/jev_hotpot_pilot_v1/protocol.json',
        'series-protocol.json': ROOT / 'pipeline/data/hotpotqa_series_v1/qwen2b/protocol.json',
    }
    for kind in ('pilot', 'main'):
        for suffix, key in (('.jsonl', 'input'), ('.questions.jsonl', 'questions')):
            f = ROOT / 'pipeline/data/hotpotqa_qwen08_v2' / (kind + suffix)
            assert sha(f) == anchor['stages'][kind][key]['sha256']
            sources[kind + suffix] = f
    for name in ('hotpotqa.py', 'apply_probe_model.py', 'baseline.py', 'preflight.py', 'verify_run.py', 'gate_report.py'):
        sources[name] = ROOT / 'pipeline' / name
    if 'gptoss20b' in selected:
        sources['make_gptoss_prompt.py'] = ROOT / 'pipeline/make_gptoss_prompt.py'
    if 'lfm26b' in selected:
        sources['make_lfm_final_prompt.py'] = ROOT / 'pipeline/make_lfm_final_prompt.py'
    if 'lfm12bthinking' in selected:
        sources['lfm_reasoning.py'] = ROOT / 'pipeline/lfm_reasoning.py'
        sources['thinking-protocol.md'] = ROOT / 'docs/LFM25-THINKING-PROTOCOL.md'
    registry = json.loads((ROOT / 'RUNS.json').read_bytes())
    for name, m in selected.items():
        src = ROOT / 'pipeline/out' / m['source_run']
        c = json.loads((src / 'config.json').read_bytes())
        p = registry['main_runs'][m['source_run']]['probe']
        assert p['point'] == 'C' and p['layer_id'] == m['layer'] and c['n_embd'] == m['width']
        if name in ('qwen9b', 'nemotron4b', 'yandex8b', 'gptoss20b', 'lfm26b', 'lfm12b', 'lfm12bthinking'):
            assert Path(c['model']).stat().st_size == m['bytes'] and sha(c['model']) == m['sha256']
        else:
            # Historical Kaggle models live in their expired /tmp, not on this PC.
            # Independently verify the immutable HF revision and LFS object hash.
            import requests
            response = requests.get('https://huggingface.co/api/models/' + m['repo'] + '/revision/' + m['revision'],
                                    params={'blobs': 'true'}, timeout=60)
            response.raise_for_status()
            data = response.json()
            remote = next(r for r in data['siblings'] if r['rfilename'] == m['file'])
            assert data['sha'] == m['revision'] and remote['size'] == m['bytes']
            assert remote['lfs']['sha256'] == m['sha256']
        sources[name + '-source-config.json'] = src / 'config.json'
        sources[name + '-source-probe.npz'] = src / 'probe_model.npz'
    manifest = {}
    for name, source in sources.items():
        shutil.copyfile(source, ds / name)
        manifest[name] = {'bytes': (ds / name).stat().st_size, 'sha256': sha(ds / name)}
    write(ds / 'source-manifest.json', {'schema_version': 1, 'files': manifest})
    dataset_id = 'odinodinodin/hs-hotpot-pair-' + stamp.lower()
    write(ds / 'dataset-metadata.json', {
        'id': dataset_id, 'title': 'Hidden states HotpotQA pair ' + stamp,
        'licenses': [{'name': 'other'}],
    })
    plans = []
    runtime = (HERE / 'runtime.py').read_text(encoding='utf-8')
    for name, model in selected.items():
        folder = out / name
        folder.mkdir()
        config = {
            'name': name, 'tag': name + '_hotpotqa_kaggle_' + stamp.lower(), 'model': model,
            'llama_commit': '785322d17f2d51e5185cf996a1f4e46d87640841',
            'llama_short': '785322d17', 'llama_build': 12033,
            'manifest': {'schema_version': 1, 'files': manifest},
            'authorization': 'Пользователь разрешил параллельные пилоты и условные основные прогоны HotpotQA; без Jev.',
            'budget': {'quota_before_hours': quota_hours,
                       'max_main_hours': None if 'session_hours' in model else 2.0,
                       'pilot_timeout_s': int(model.get('session_hours', 3) * 1200),
                       'main_timeout_s': int(model['session_hours'] * 3600) if 'session_hours' in model else 7200,
                       'kernel_timeout_s': int(model.get('session_hours', 4) * 3600),
                       'two_kernels_worst_case_gpu_hours': gpu_hours,
                       'reserved_existing_gpu_hours': reserved_gpu_hours,
                       'archive_reserve_s': 300},
        }
        script = 'CONFIG = ' + repr(config) + '\n' + runtime
        (folder / 'run.py').write_text(script, encoding='utf-8', newline='\n')
        compile(script, str(folder / 'run.py'), 'exec')
        kernel_id = 'odinodinodin/hotpotqa-' + name + '-' + stamp.lower()
        write(folder / 'kernel-metadata.json', {
            'id': kernel_id, 'title': 'HotpotQA ' + name + ' ' + stamp,
            'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
            'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
            'dataset_sources': [dataset_id], 'competition_sources': [], 'kernel_sources': [],
        })
        plans.append({'name': name, 'kernel': kernel_id, 'folder': str(folder), 'config': config})
    write(out / 'submission-plan.json', {'stamp': stamp, 'dataset': dataset_id,
                                       'dataset_folder': str(ds), 'kernels': plans})
    print(out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+', choices=tuple(MODELS))
    parser.add_argument('--quota-hours', type=float, required=True,
                        help='remaining GPU quota just checked through the authenticated API')
    parser.add_argument('--reserved-gpu-hours', type=float, default=0., help='conservative reserve for existing sessions')
    args = parser.parse_args()
    prepare(args.models, args.quota_hours, args.reserved_gpu_hours)
