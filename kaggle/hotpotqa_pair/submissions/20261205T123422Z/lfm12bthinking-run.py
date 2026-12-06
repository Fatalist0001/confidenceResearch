CONFIG = {'name': 'lfm12bthinking', 'tag': 'lfm12bthinking_hotpotqa_kaggle_20261205t123422z', 'model': {'repo': 'LiquidAI/LFM2.5-1.2B-Thinking-GGUF', 'file': 'LFM2.5-1.2B-Thinking-Q4_0.gguf', 'revision': 'b71945805f7d4d87dabd73e26098d44bcad6c35f', 'sha256': 'b7739ac36c81bb412f93127e5c3ec3af636bd52ef656ea8c4a88289bf9df5608', 'bytes': 695755392, 'source_run': 'main_lfm25_1p2b_thinking_r32_q4_v2', 'layer': 9, 'width': 2048, 'n_layers': 16, 'add_bos': True, 'first_token': 1, 'gpu_layers': 99, 'session_hours': 3, 'thinking_protocol': True, 'model_provenance': 'Размер и SHA-256 совпали с исходным локальным GGUF; фиксированный reasoning 32 / final 64 / replay, A после reasoning.'}, 'llama_commit': '785322d17f2d51e5185cf996a1f4e46d87640841', 'llama_short': '785322d17', 'llama_build': 12033, 'manifest': {'schema_version': 1, 'files': {'hidden-states.cpp': {'bytes': 70675, 'sha256': '035929fdd98ec8fcf9075529ac89691807a404c073a4010d50e3bf67b0a4103f'}, 'hidden-states-CMakeLists.txt': {'bytes': 724, 'sha256': '9494e66b6346f383e3e56643e8718cc50e4dd816767c9c9c2a4c9190884f1e8b'}, 'prompt_dump.cpp': {'bytes': 6268, 'sha256': 'd02f439373b3bd82d74b896c9308d74c2d68aec419ec20a1f39c2ae1256c0e39'}, 'examples-CMakeLists.txt': {'bytes': 1086, 'sha256': 'd5fc71bf0fb6cec550f9d84f4708203be54ec840aea56c50855f5821f5d0e8d1'}, 'anchor-protocol.json': {'bytes': 37067, 'sha256': 'f0f1f88cfc277247d97c37f2acf8ec8c0728a7b85a9121e8c9fcbf5d830d0657'}, 'split-reference.json': {'bytes': 44773, 'sha256': 'f7a7e1baf11caaccd4c34f12b0842720580dd53d16633372e7d5f6adfda6a948'}, 'series-protocol.json': {'bytes': 65602, 'sha256': 'f22232207f4ad3624d5c9526395763f922111c53a9a1f5990ca18be1cdc2996b'}, 'pilot.jsonl': {'bytes': 1265509, 'sha256': 'fca3b9290ea3a8811fe6c129c680b9fb754afd604a16de38828f7a22dfa2edcb'}, 'pilot.questions.jsonl': {'bytes': 36744, 'sha256': '2d330103191039f328923e8f8a48eb3b598d0703433923c3a1f950f8348fd82f'}, 'main.jsonl': {'bytes': 3028553, 'sha256': 'b0c129dfbc42983189b1f9bf8112142bc32fc2f9757e1914ef2e5a41fd639af5'}, 'main.questions.jsonl': {'bytes': 91617, 'sha256': '0d8c8928b34e6d31fdd2c92344e198e4d127dbba3e993d401a6a25e69ffac5aa'}, 'hotpotqa.py': {'bytes': 31340, 'sha256': 'c059eae1a2cb3ca322fed5fdaf7d8730c07a9b6d6aab9d33ee72fa9eb42b70a4'}, 'apply_probe_model.py': {'bytes': 5551, 'sha256': '15e7d7ab8169242da11b58f80579e0c7e90a7444ef0a589e97873f178f7421ed'}, 'baseline.py': {'bytes': 11071, 'sha256': '24d6039c2ea558ab229e54e880bd43cefc244edb7ee403613562a71e6776c74f'}, 'preflight.py': {'bytes': 7180, 'sha256': '5f328be4c8a9ced4129eca92130e4f15a3383a6081054d43f12571d64eb07a31'}, 'verify_run.py': {'bytes': 16105, 'sha256': 'a87edb9822b99d629ca76456cbbb3b8de648bd0b225557899bd9488e476a606c'}, 'gate_report.py': {'bytes': 19822, 'sha256': '982447d43eca918b3c3ca7abdd6bb6493337767a8c5af435b6353a4035b0c90d'}, 'lfm_reasoning.py': {'bytes': 17940, 'sha256': 'd14aff4869122144c20a96aa93253a16df9a891c3f94814a98f861b618d50baf'}, 'thinking-protocol.md': {'bytes': 8904, 'sha256': '2f711335a0bac7f6de8ee3b332c9ad5e223fa4a30e729e7051f927f223c1024f'}, 'lfm12b-source-config.json': {'bytes': 958, 'sha256': '01ff7a6437e463e3a08d3d1ddc40bc5cd62a8bb4f5b89d5b99f778760e88a87d'}, 'lfm12b-source-probe.npz': {'bytes': 52360, 'sha256': '4267db2964a32369426db7fa94a57d7ae343334dc1738e894285a219f58450ec'}, 'lfm12bthinking-source-config.json': {'bytes': 1021, 'sha256': 'd603819dff5f783496a1d8c3d9815636750744273bd520dac4a7c8478f796f14'}, 'lfm12bthinking-source-probe.npz': {'bytes': 52936, 'sha256': 'b48c64b7c5060db5e051a590082a1a9487b3cc47d04a0d0c7712d04b0d2980d0'}}}, 'authorization': 'Пользователь разрешил параллельные пилоты и условные основные прогоны HotpotQA; без Jev.', 'budget': {'quota_before_hours': 30.0, 'max_main_hours': None, 'pilot_timeout_s': 3600, 'main_timeout_s': 10800, 'kernel_timeout_s': 10800, 'two_kernels_worst_case_gpu_hours': 10, 'reserved_existing_gpu_hours': 4.0, 'archive_reserve_s': 300}}
"""Autonomous Kaggle script body; CONFIG is prepended by prepare.py.

All durable outputs live under /kaggle/working. Model/build caches stay in /tmp.
Failures are recorded and terminate normally so a committed version saves evidence.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

START = time.monotonic()
WORK = Path('/kaggle/working')
BUILD = Path('/tmp/hs-llama')
MODEL_DIR = Path('/tmp/hs-model')
MODEL = MODEL_DIR / CONFIG['model']['file']
BIN = BUILD / 'build/bin/llama-hidden-states'
DUMP = BUILD / 'build/bin/hs-prompt-dump'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HOME'] = '/tmp/hs-hf'


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(args, log, timeout=900, env=None):
    """Bound child processes and retain diagnostics even on timeout/failure."""
    log = Path(log)
    require(not log.exists(), 'refuse to overwrite log: ' + str(log))
    t0 = time.monotonic()
    print('RUN', [str(v) for v in args], flush=True)
    with log.open('x', encoding='utf-8') as f:
        try:
            p = subprocess.run([str(v) for v in args], stdout=f, stderr=subprocess.STDOUT,
                               timeout=timeout, env=env)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = -999
    elapsed = time.monotonic() - t0
    text = log.read_text(encoding='utf-8', errors='replace')
    print(log.name, 'rc', code, 'seconds', round(elapsed, 1), text[-1800:], flush=True)
    require(code == 0, 'command failed or timed out: ' + log.name)
    return elapsed, text


def archive(stage):
    """Never includes weights, build caches, credentials or previous archives."""
    files = [p for p in sorted(WORK.rglob('*')) if p.is_file()
             and p.suffix not in ('.zip', '.tmp') and p.name != 'output-manifest.json']
    manifest = {p.relative_to(WORK).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in files}
    write(WORK / ('output-manifest-' + stage + '.json'), manifest)
    with zipfile.ZipFile(WORK / ('hotpotqa-' + CONFIG['tag'] + '-' + stage + '.zip'),
                         'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:
            z.write(p, p.relative_to(WORK).as_posix())
        z.write(WORK / ('output-manifest-' + stage + '.json'), 'output-manifest-' + stage + '.json')
    print('ARCHIVE READY', stage, len(files), 'files', flush=True)


def setup():
    write(WORK / 'execution-config.json', CONFIG)
    candidates = list(Path('/kaggle/input').rglob('source-manifest.json'))
    require(len(candidates) == 1, 'need exactly one isolated source dataset')
    src = candidates[0].parent
    require(json.loads(candidates[0].read_bytes()) == CONFIG['manifest'], 'wrong mounted dataset version')
    for name, rec in CONFIG['manifest']['files'].items():
        p = src / name
        require(p.stat().st_size == rec['bytes'] and sha(p) == rec['sha256'], 'dataset fingerprint mismatch: ' + name)
    shutil.copyfile(candidates[0], WORK / 'source-manifest.json')
    sys.path.insert(0, str(src))
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    write(WORK / 'gpu-info.json', {'gpu': gpu})
    require(len(gpu.strip().splitlines()) >= 2, 'two T4 GPUs required by the frozen budget/split')
    require(min(int(v.rsplit(',', 1)[1]) for v in gpu.strip().splitlines()[:2]) >= 14000, 'insufficient VRAM')
    print('GPU', gpu, flush=True)
    require(shutil.disk_usage('/tmp').free > CONFIG['model']['bytes'] + 8 * 2**30
            and shutil.disk_usage(WORK).free > 2 * 2**30,
            'insufficient temporary/output storage')
    BUILD.mkdir(exist_ok=False)
    # Archive download is reliable even when GitHub refuses fetch by arbitrary SHA.
    command(['curl', '-L', '--fail', '--retry', '3', '-o', '/tmp/hs-upstream.tar.gz',
             'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/' + CONFIG['llama_commit']],
            WORK / 'download-source.log', 300)
    command(['tar', '-xzf', '/tmp/hs-upstream.tar.gz', '--strip-components=1', '-C', BUILD], WORK / 'unpack.log', 120)
    custom = BUILD / 'examples/hidden-states'
    custom.mkdir(exist_ok=True)
    for source, dest in [('hidden-states.cpp', custom / 'hidden-states.cpp'),
                         ('hidden-states-CMakeLists.txt', custom / 'CMakeLists.txt'),
                         ('prompt_dump.cpp', custom / 'prompt_dump.cpp'),
                         ('examples-CMakeLists.txt', BUILD / 'examples/CMakeLists.txt')]:
        shutil.copyfile(src / source, dest)
    if CONFIG['model'].get('no_template') or CONFIG['model'].get('thinking_protocol'):
        # This diagnostic copy tokenizes already rendered text.
        dump_source = custom / 'prompt_dump.cpp'
        text = dump_source.read_text(encoding='utf-8')
        old = 'const std::string prompt = render(tmpls, input["question"].get<std::string>(), false);'
        require(text.count(old) == 1, 'unexpected prompt dump source')
        text = text.replace(old, 'const std::string prompt = input["question"].get<std::string>();')
        dump_source.write_text(text, encoding='utf-8')
        write(WORK / 'prompt-dump-adaptation.json', {'purpose': 'raw token counts for pre-rendered input',
              'original_sha256': sha(src / 'prompt_dump.cpp'), 'compiled_sha256': sha(dump_source)})
    stubs = Path('/tmp/hs-cuda-stubs')
    stubs.mkdir()
    driver = next((p for p in [Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1'),
                              Path('/usr/local/cuda/lib64/stubs/libcuda.so'),
                              Path('/usr/local/cuda/compat/libcuda.so.1')] if p.exists()), None)
    require(driver is not None, 'CUDA driver/stub missing')
    (stubs / 'libcuda.so').symlink_to(driver)
    configure = ['cmake', '-S', BUILD, '-B', BUILD / 'build', '-DCMAKE_BUILD_TYPE=Release',
                 '-DGGML_CUDA=ON', '-DCMAKE_CUDA_ARCHITECTURES=75', '-DGGML_NATIVE=OFF',
                 '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_SERVER=OFF',
                 '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_EXAMPLES=ON',
                 '-DLLAMA_BUILD_COMMIT=' + CONFIG['llama_short'],
                 '-DLLAMA_BUILD_NUMBER=' + str(CONFIG['llama_build']),
                 '-DCMAKE_LIBRARY_PATH=' + str(stubs), '-DCUDAToolkit_ROOT=/usr/local/cuda']
    command(configure, WORK / 'configure.log', 300)
    command(['cmake', '--build', BUILD / 'build', '-j', str(min(4, os.cpu_count() or 2)),
             '--target', 'llama-hidden-states', 'hs-prompt-dump'], WORK / 'build.log', 2400)
    _, version = command([BIN, '--version'], WORK / 'version.log', 60)
    require('build 12033' in version and CONFIG['llama_short'] in version, 'wrong binary build/commit')
    # Public immutable HF revisions; historical hash-comparison limits are recorded
    # in CONFIG['model']['model_provenance'] when a source model was not retained.
    MODEL_DIR.mkdir()
    url = 'https://huggingface.co/' + CONFIG['model']['repo'] + '/resolve/' + CONFIG['model']['revision'] + '/' + MODEL.name
    command(['curl', '-L', '--fail', '--retry', '3', '-o', MODEL, url], WORK / 'download-model.log', 1200)
    require(MODEL.stat().st_size == CONFIG['model']['bytes'] and sha(MODEL) == CONFIG['model']['sha256'],
            'model size/SHA differs from canonical local source')
    return src


def stage_input(src, kind):
    suffix = '.lfm-final.jsonl' if CONFIG['model'].get('prompt_builder') == 'lfm_final' else '.harmony.jsonl'
    return WORK / (kind + suffix) if CONFIG['model'].get('no_template') else src / (kind + '.jsonl')


def render_prompt(question):
    if CONFIG['model'].get('prompt_builder') == 'lfm_final':
        import make_lfm_final_prompt as builder
        return builder.render(question)
    import make_gptoss_prompt as builder
    prefix = builder.PREFIX.format(system=builder.SYSTEM_TEMPLATE.format(date=CONFIG['model']['prompt_date']))
    return prefix + builder.strip_instruction(question) + builder.SUFFIX


def prompts(src):
    import hotpotqa as hp
    results = {}
    # Keep exact input bytes and preserve every supplied paragraph and question ID.
    for kind, n in [('pilot', 200), ('main', 500)]:
        inp = stage_input(src, kind)
        if CONFIG['model'].get('thinking_protocol'):
            import lfm_reasoning as lr
            inp = WORK / (kind + '.reasoning-prompt.jsonl')
            hp.write_jsonl(inp, [dict(r, question=lr.render_lfm_prompt(r['question']))
                                for r in hp.read_jsonl(src / (kind + '.jsonl'))])
        if CONFIG['model'].get('no_template'):
            original = hp.read_jsonl(src / (kind + '.jsonl'))
            rows = [dict(r, question=render_prompt(r['question'])) for r in original]
            if CONFIG['model'].get('prompt_builder') == 'lfm_final':
                require(all(render_prompt(r['question']) == r['question'] for r in rows), 'prompt builder not idempotent')
            else:
                import make_gptoss_prompt as builder
                require(all(builder.strip_instruction(r['question']) == builder.strip_instruction(builder.strip_instruction(r['question']))
                            for r in original), 'prompt builder not idempotent')
            hp.write_jsonl(inp, rows)
        rows = hp.read_jsonl(inp)
        require(len(rows) == n and all(r['question'].count(hp.INSTRUCTION) == 1 for r in rows), 'wrong inputs')
        output = WORK / (kind + '.tokens.jsonl')
        with output.open('x', encoding='utf-8') as out, (WORK / (kind + '.tokens.stderr.log')).open('x') as err:
            p = subprocess.run([str(DUMP), str(MODEL), '--batch', str(inp)], stdout=out, stderr=err, timeout=600)
        require(p.returncode == 0, 'prompt dump failed')
        tokens = hp.read_jsonl(output)
        m = CONFIG['model']
        results[kind] = hp.check_token_counts(tokens, rows, add_bos=m['add_bos'], first_token=m['first_token'])
    require(set(r['id'] for r in hp.read_jsonl(src / 'pilot.jsonl')).isdisjoint(
        r['id'] for r in hp.read_jsonl(src / 'main.jsonl')), 'pilot/main overlap')
    write(WORK / 'prompt-check.json', {'passed': True, 'stages': results})


def thinking_input(src, kind, timeout):
    """Use the frozen 32/64/replay recipe and preserve every intermediate pass."""
    import hotpotqa as hp
    import lfm_reasoning as lr
    root = WORK / (kind + '-thinking')
    root.mkdir(exist_ok=False)
    source = src / (kind + '.jsonl')
    start = time.monotonic()
    for name, inp, budget, raw in [('reasoning', source, 32, False),
                                    ('final', root / 'final-prompts.jsonl', 64, True)]:
        if name == 'final':
            lr.build_final_prompts(source, root / 'reasoning/meta.jsonl', inp, 32)
            tokens_path = root / 'final.tokens.jsonl'
            with tokens_path.open('x', encoding='utf-8') as out, (root / 'final.tokens.stderr.log').open('x') as err:
                proc = subprocess.run([str(DUMP), str(MODEL), '--batch', str(inp)], stdout=out, stderr=err, timeout=600)
            require(proc.returncode == 0, 'final prompt diagnostic failed')
            hp.check_token_counts(hp.read_jsonl(tokens_path), hp.read_jsonl(inp),
                                  add_bos=True, first_token=CONFIG['model']['first_token'])
        args = [BIN, '-m', MODEL, '--batch', inp, '--out', root / name, '--generate',
                '--max-new-tokens', str(budget), '--max-len', '8192',
                '--layers', str(CONFIG['model']['layer']), '-ngl', '99', '-sm', 'layer', '-ts', '1,1']
        if raw:
            args += ['--no-template']
        left = timeout - (time.monotonic() - start)
        require(left > 0, 'thinking preparation exhausted stage budget')
        command(args, root / (name + '.log'), left)
        meta = hp.read_jsonl(root / name / 'meta.jsonl')
        original = hp.read_jsonl(source)
        require(len(meta) == len(original) and [r['id'] for r in meta] == [r['id'] for r in original]
                and all(r['status'] == 'ok' and r['generated'] for r in meta), 'incomplete thinking pass')
    state = root / 'state-input.jsonl'
    summary = lr.extract_finals(root / 'final-prompts.jsonl', root / 'final/meta.jsonl',
                                state, root / 'eval-meta.jsonl', root / 'summary.json')
    require(summary['coverage'] >= .95, 'thinking final coverage below 95%')
    return state


def stage(src, kind):
    import hotpotqa as hp
    import numpy as np
    n = 200 if kind == 'pilot' else 500
    target = WORK / 'out' / (kind + '_' + CONFIG['tag'])
    require(not target.exists(), 'refuse resume/overwrite of existing run')
    target.parent.mkdir(exist_ok=True)
    args = [BIN, '-m', MODEL, '--batch', stage_input(src, kind), '--out', target,
             '--generate', '--max-new-tokens', '64', '--max-len', '8192',
             '--layers', str(CONFIG['model']['layer']), '-ngl', str(CONFIG['model'].get('gpu_layers', 99)),
             '-sm', 'layer', '-ts', '1,1']
    if CONFIG['model'].get('no_template'):
        args += ['--no-template']
        if 'batch_rows' in CONFIG['model']:
            args += ['--batch-rows', str(CONFIG['model']['batch_rows'])]
    if 'context_size' in CONFIG['model']:
        require(CONFIG['model']['context_size'] >= 8192 * CONFIG['model'].get('batch_rows', 1),
                'context per sequence is smaller than max_len')
        args += ['-c', str(CONFIG['model']['context_size'])]
    remaining = CONFIG['budget']['kernel_timeout_s'] - (time.monotonic() - START)
    timeout = min(CONFIG['budget'][kind + '_timeout_s'],
                  remaining - CONFIG['budget'].get('archive_reserve_s', 300))
    require(timeout > 0, 'not enough session time to start ' + kind + ' and save outputs')
    started = time.monotonic()
    thinking = CONFIG['model'].get('thinking_protocol', False)
    actual_input = stage_input(src, kind)
    if thinking:
        actual_input = thinking_input(src, kind, timeout)
        args[args.index('--batch') + 1] = actual_input
        args.remove('--generate')
        args += ['--no-template']
    left = timeout - (time.monotonic() - started)
    require(left > 0, 'not enough stage time for state replay')
    command(args, WORK / (kind + '.log'), left)
    elapsed = time.monotonic() - started
    if thinking:
        import lfm_reasoning as lr
        (target / 'meta.jsonl').rename(target / 'meta.raw.jsonl')
        lr.finalize_replay(target / 'meta.raw.jsonl', target / 'meta.jsonl')
    cfg = hp.read_json(target / 'config.json')
    meta = hp.read_jsonl(target / 'meta.jsonl')
    questions = hp.read_jsonl(src / (kind + '.questions.jsonl'))
    require(len(meta) == n and [r['id'] for r in meta] == [r['id'] for r in questions], 'wrong row/ID count')
    require(cfg['layers'] == [CONFIG['model']['layer']] and cfg['n_embd'] == CONFIG['model']['width']
            and cfg['n_layers'] == CONFIG['model']['n_layers'] and cfg['n_examples'] == n,
            'wrong selected layer or config dimensions')
    require(cfg['llama_cpp_commit'].startswith(CONFIG['llama_short']) and cfg['llama_cpp_build'] == 12033
            and cfg['max_len'] == 8192 and cfg['max_new_tokens'] == 64
            and cfg['generate'] == (not thinking)
            and cfg['template'] == (not (CONFIG['model'].get('no_template', False) or thinking))
            and not cfg['thinking'], 'execution config drift')
    for point in ('a', 'c'):
        array = np.load(target / ('hidden_' + point + '.npy'), mmap_mode='r')
        require(array.shape == (n, 1, CONFIG['model']['width']) and array.dtype == np.float16
                and np.isfinite(array).all() and np.all(np.any(array != 0, axis=2)), 'invalid hidden states')
    labels = hp.label_rows(meta, questions)
    hp.write_csv(target / 'labels.csv', labels)
    command([sys.executable, src / 'verify_run.py', '--dir', target, '--full',
             '--label-column', 'hotpot_em', '--required-splits', 'test',
              '--input', actual_input, '--json', target / 'verify.json'],
            WORK / (kind + '-verify.log'), 180)
    require(hp.read_json(target / 'verify.json')['fails'] == 0, 'full verification failed')
    command([sys.executable, src / 'gate_report.py', '--dir', target,
              '--input', actual_input, '--log', WORK / (kind + '.log'),
             '--stage', kind, '--profile', CONFIG['name'], '--profiles-file', WORK / 'profiles.json',
             '--label-column', 'hotpot_em', '--json', target / 'gate.json'],
            WORK / (kind + '-gate.log'), 180)
    gate = hp.read_json(target / 'gate.json')
    require(gate['passed'], 'answer/structure/class balance gate failed')
    # Budget uses wall time including load; deliberately conservative.
    estimated = elapsed * 500 / n / 3600
    report = {'stage': kind, 'elapsed_s': elapsed, 'projected_main_hours': estimated,
              'rows': n, 'em_correct': sum(r['hotpot_em'] for r in labels),
              'gate_passed': True, 'verify_fails': 0,
              'sample_answers': [{'id': r['id'], 'answer': r.get('answer'), 'gold': q['answer'],
                                  'truncated': r.get('truncated')} for r, q in zip(meta[:12], questions[:12])],
              'truncated_answers': [{'id': r['id'], 'answer': r.get('answer')} for r in meta if r.get('truncated')]}
    write(WORK / (kind + '-summary.json'), report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def run():
    src = setup()
    prompts(src)
    write(WORK / 'profiles.json', {'defaults': {}, 'profiles': {CONFIG['name']: {
        'pilot_gate': {'max_estimated_hours': CONFIG['budget']['max_main_hours']
                       if CONFIG['budget']['max_main_hours'] is not None
                       else CONFIG['budget']['kernel_timeout_s'] / 3600},
        'evaluation': {'label_column': 'hotpot_em', 'expected_rows': {'pilot': 200, 'main': 500}},
    }}})
    shutil.copyfile(src / 'series-protocol.json', WORK / 'reference-series-protocol.json')
    for name in ('anchor-protocol.json', 'split-reference.json'):
        shutil.copyfile(src / name, WORK / name)
    pilot = stage(src, 'pilot')
    archive('pilot')
    limit = CONFIG['budget']['max_main_hours']
    require(limit is None or pilot['projected_main_hours'] <= limit,
            'pilot too slow; full run not authorized by budget')
    require(time.monotonic() - START + pilot['projected_main_hours'] * 3600
            + CONFIG['budget'].get('archive_reserve_s', 300) < CONFIG['budget']['kernel_timeout_s'],
            'not enough session time for main and final save')
    write(WORK / 'main-authorization.json', {'pilot_passed': True, 'projected_main_hours': pilot['projected_main_hours'],
          'max_main_hours': CONFIG['budget']['max_main_hours'], 'quota_before_hours': CONFIG['budget']['quota_before_hours'],
          'gpu_layers': CONFIG['model'].get('gpu_layers', 99),
          'kernel_timeout_s': CONFIG['budget']['kernel_timeout_s'],
          'user_authorized_conditional_main': True, 'jev_called': False})
    main = stage(src, 'main')
    write(WORK / 'SUCCESS.json', {'pilot': pilot, 'main': main, 'tag': CONFIG['tag'], 'jev_called': False})


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        traceback.print_exc()
        write(WORK / 'FAILURE.json', {'error': str(exc), 'traceback': traceback.format_exc(),
                                     'tag': CONFIG['tag'], 'elapsed_s': time.monotonic() - START})
    finally:
        try:
            archive('final')
        except Exception:
            traceback.print_exc()
        print('FINISHED. Download this saved kernel version outputs; local PC is not required.', flush=True)
