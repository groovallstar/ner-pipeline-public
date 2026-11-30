"""실서비스 없이 Compose가 해석한 인증과 게시 주소를 검증한다."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _require_compose():
    """실제 해석 검사만 Compose 설치를 요구한다."""
    if shutil.which('docker') is None:
        pytest.skip('docker CLI is unavailable')
    probe = subprocess.run(['docker', 'compose', 'version'],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip('docker compose plugin is unavailable')


def _compose(service, **settings):
    _require_compose()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('NER_SERVER_', 'VLLM_', 'COMPOSE_'))}
    env.update(settings)
    return subprocess.run(
        ['docker', 'compose', '--env-file', '/dev/null', '-f',
         str(_ROOT / 'docker' / service / 'docker-compose.yml'),
         'config', '--format', 'json'],
        env=env, capture_output=True, text=True, check=False,
    )


@pytest.mark.parametrize('service,key', [
    ('server', 'NER_SERVER_API_KEY'), ('vllm', 'VLLM_API_KEY'),
])
@pytest.mark.parametrize('value', [None, ''])
def test_compose_requires_key(service, key, value):
    settings = {} if value is None else {key: value}
    proc = _compose(service, **settings)
    assert proc.returncode != 0
    assert key in proc.stderr


@pytest.mark.parametrize('service,name,key,prefix,port', [
    ('server', 'ner-server', 'NER_SERVER_API_KEY', 'NER_SERVER', 8008),
    ('vllm', 'vllm', 'VLLM_API_KEY', 'VLLM', 8000),
])
def test_compose_limits_publish_and_passes_key(service, name, key, prefix, port):
    settings = {key: 'fixture-only', 'VLLM_MODEL': 'fixture-model'}
    proc = _compose(service, **settings)
    assert proc.returncode == 0, proc.stderr
    svc = json.loads(proc.stdout)['services'][name]
    assert svc['ports'][0]['host_ip'] == '127.0.0.1'
    assert svc['ports'][0]['target'] == port
    assert svc['environment'][key] == settings[key]
    assert settings[key] not in (svc.get('command') or [])
    settings[f'{prefix}_BIND_HOST'] = '192.0.2.1'
    proc = _compose(service, **settings)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)['services'][name]['ports'][0][
        'host_ip'] == '192.0.2.1'


@pytest.mark.parametrize('script,model,port,gpu,extra', [
    ('start-gemma4-31b-awq-8bit.sh',
     'cyankiwi/gemma-4-31B-it-AWQ-8bit', '8081', '1', ''),
    ('start-qwen3.8-27b-w4a16-awq.sh',
     'philbert440/Qwen3.8-27B-W4A16-AWQ', '8082', '2',
     '--enable-prefix-caching'),
])
@pytest.mark.parametrize('valid', [False, True])
def test_launchers_validate_before_down_and_preserve_model(
        tmp_path, script, model, port, gpu, extra, valid):
    stub = tmp_path / 'docker'
    stub.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
print(json.dumps({'args': args, 'model': os.environ['VLLM_MODEL'],
                 'port': os.environ['VLLM_PORT'],
                 'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                 'extra': os.environ['VLLM_EXTRA_ARGS']}),
      file=open(os.environ['CALLS'], 'a'))
if 'config' in args and not os.environ.get('VLLM_API_KEY'):
    sys.exit(19)
if 'config' in args:
    print(json.dumps({'services': {'vllm': {'environment': {
        'VLLM_API_KEY': os.environ['VLLM_API_KEY']}}}}))
''')
    stub.chmod(0o755)
    env = dict(os.environ)
    env['PATH'] = f'{tmp_path}{os.pathsep}{env["PATH"]}'
    env['VLLM_API_KEY'] = 'fixture-only' if valid else ''
    env['CALLS'] = str(tmp_path / 'calls.jsonl')
    proc = subprocess.run(
        ['bash', str(_ROOT / 'docker' / 'vllm' / script)],
        env=env, cwd=tmp_path, capture_output=True, text=True,
    )
    calls = [json.loads(line) for line in
             Path(env['CALLS']).read_text().splitlines()]
    assert 'config' in calls[0]['args']
    assert '--format' in calls[0]['args']
    assert (proc.returncode == 0) is valid
    assert len(calls) == (3 if valid else 1)
    for call in calls:
        assert (call['model'], call['port'], call['gpu'], call['extra']) == (
            model, port, gpu, extra)
    if valid:
        assert 'down' in calls[1]['args']
        assert 'up' in calls[2]['args']
        assert 'Authorization: Bearer $VLLM_API_KEY' in proc.stdout
        assert env['VLLM_API_KEY'] not in proc.stdout + proc.stderr


@pytest.mark.parametrize('script,service,key_name', [
    ('server/start.sh', 'ner-server', 'NER_SERVER_API_KEY'),
    ('vllm/start-gemma4-31b-awq-8bit.sh', 'vllm', 'VLLM_API_KEY'),
    ('vllm/start-qwen3.8-27b-w4a16-awq.sh', 'vllm', 'VLLM_API_KEY'),
])
@pytest.mark.parametrize('value', ['', ' \t', '\u2003'])
def test_start_rejects_blank_resolved_key_before_down(
        tmp_path, script, service, key_name, value):
    stub = tmp_path / 'docker'
    stub.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ['CALLS'], 'a') as f:
    f.write(json.dumps(args) + '\\n')
if 'config' in args and '--format' in args:
    print(os.environ['CONFIG'])
''')
    stub.chmod(0o755)
    calls = tmp_path / 'calls'
    env = dict(os.environ)
    env.update(PATH=f'{tmp_path}{os.pathsep}{env["PATH"]}', CALLS=str(calls),
               CONFIG=json.dumps({'services': {service: {'environment': {
                   key_name: value}}}}))
    # 셸 키가 정상이어도 Compose가 해석한 값으로 판정해야 한다.
    env[key_name] = 'fixture-shell-key'
    proc = subprocess.run(['bash', str(_ROOT / 'docker' / script)],
                          env=env, cwd=tmp_path, capture_output=True, text=True)
    history = [json.loads(line) for line in calls.read_text().splitlines()]
    assert proc.returncode != 0
    assert not any('down' in args or 'up' in args for args in history)
    assert 'fixture-shell-key' not in proc.stdout + proc.stderr
    assert not proc.stdout


@pytest.mark.parametrize('service,name,key', [
    ('server', 'ner-server', 'NER_SERVER_API_KEY'),
    ('vllm', 'vllm', 'VLLM_API_KEY'),
])
def test_actual_compose_whitespace_key_fails_preflight(service, name, key):
    proc = _compose(service, **{key: ' \t', 'VLLM_MODEL': 'fixture'})
    assert proc.returncode == 0, proc.stderr
    validation = subprocess.run(
        ['python3', str(_ROOT / 'docker' / 'validate-api-key.py'), name, key],
        input=proc.stdout, capture_output=True, text=True)
    assert validation.returncode == 1
    assert not validation.stdout
    assert validation.stderr == (
        'Invalid API key configuration; startup aborted.\n')


@pytest.mark.parametrize('script,key', [
    ('server/start.sh', 'NER_SERVER_API_KEY'),
    ('vllm/start-gemma4-31b-awq-8bit.sh', 'VLLM_API_KEY'),
    ('vllm/start-qwen3.8-27b-w4a16-awq.sh', 'VLLM_API_KEY'),
])
def test_bad_env_compose_stderr_is_private(tmp_path, script, key):
    """실제 Compose 파서만 실행하고 서비스 명령은 대역에서 차단한다."""
    _require_compose()
    docker = shutil.which('docker')
    marker = 'fixture-env-secret'
    env_file = tmp_path / 'broken.env'
    env_file.write_text(f'{key}="{marker}\n')
    calls = tmp_path / 'calls.jsonl'
    stub = tmp_path / 'docker'
    stub.write_text('''#!/usr/bin/env python3
import json, os, subprocess, sys
args = sys.argv[1:]
with open(os.environ['CALLS'], 'a') as f:
    f.write(json.dumps(args) + '\\n')
if 'config' not in args:
    sys.exit(91)
result = subprocess.run([os.environ['REAL_DOCKER'], 'compose', '--env-file',
                         os.environ['FIXTURE_ENV'], *args[1:]],
                        capture_output=True)
sys.stdout.buffer.write(result.stdout)
sys.stderr.buffer.write(result.stderr)
sys.exit(result.returncode)
''')
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('NER_SERVER_', 'VLLM_', 'COMPOSE_'))}
    env.update(PATH=f'{tmp_path}{os.pathsep}{env["PATH"]}', CALLS=str(calls),
               REAL_DOCKER=docker, FIXTURE_ENV=str(env_file))
    baseline = subprocess.run([docker, 'compose', '--env-file', str(env_file),
                               '-f', str(_ROOT / 'docker' / script).replace(
                                   script.split('/')[-1], 'docker-compose.yml'),
                               'config', '--format', 'json'],
                              env=env, capture_output=True, text=True)
    assert baseline.returncode != 0
    assert marker in baseline.stderr
    proc = subprocess.run(['bash', str(_ROOT / 'docker' / script)],
                          env=env, cwd=tmp_path, capture_output=True, text=True)
    history = [json.loads(line) for line in calls.read_text().splitlines()]
    assert proc.returncode == baseline.returncode
    assert all('config' in args for args in history)
    assert marker not in proc.stdout + proc.stderr
    assert not proc.stdout


@pytest.mark.parametrize('script', [
    'server/start.sh', 'vllm/start-gemma4-31b-awq-8bit.sh',
    'vllm/start-qwen3.8-27b-w4a16-awq.sh',
])
def test_preflight_failure_code_and_private_diagnostics(tmp_path, script):
    stub = tmp_path / 'docker'
    stub.write_text('''#!/usr/bin/env python3
import sys
if 'config' not in sys.argv:
    raise SystemExit(91)
print('fixture-config-secret')
print('fixture-config-secret', file=sys.stderr)
raise SystemExit(17)
''')
    stub.chmod(0o755)
    env = dict(os.environ)
    env['PATH'] = f'{tmp_path}{os.pathsep}{env["PATH"]}'
    proc = subprocess.run(['bash', str(_ROOT / 'docker' / script)],
                          env=env, cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 17
    assert 'fixture-config-secret' not in proc.stdout + proc.stderr
    assert not proc.stdout


@pytest.mark.parametrize('key', [
    ' fixture-key', 'fixture-key ', '\tfixture-key', 'fixture-key\n',
    '\u2003fixture-key', 'fixture-key\u2003',
])
def test_padded_key_preflight_rejected_without_values(key):
    validation = subprocess.run(
        ['python3', str(_ROOT / 'docker' / 'validate-api-key.py'),
         'fixture', 'API_KEY'],
        input=json.dumps({'services': {'fixture': {'environment': {
            'API_KEY': key}}}}), capture_output=True, text=True)
    assert validation.returncode == 1
    assert 'fixture-key' not in validation.stdout + validation.stderr
    assert not validation.stdout


@pytest.mark.parametrize('command', [
    ['python3', '-c', 'print("fixture-json-secret")'],
    ['/nonexistent/fixture-executable-secret'],
])
def test_preflight_other_errors_have_value_free_diagnostics(command):
    validation = subprocess.run(
        ['python3', str(_ROOT / 'docker' / 'validate-api-key.py'),
         'fixture', 'API_KEY', *command], capture_output=True, text=True)
    assert validation.returncode == 1
    assert not validation.stdout
    assert 'fixture-json-secret' not in validation.stderr
    assert 'fixture-executable-secret' not in validation.stderr
    assert 'Traceback' not in validation.stderr
