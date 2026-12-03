"""번역 클라이언트의 인증·로깅·응답 경계를 합성 HTTP로 검증한다."""

import logging
import os
import traceback

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import ServerConfig
from server.translate import LLMTranslator


@pytest.fixture
def backend_client(monkeypatch):
    """실제 SDK를 유지하고 네트워크 transport만 대체한다."""
    original = openai.OpenAI
    clients = []

    def install(callback):
        transport = httpx2.Client(transport=httpx2.MockTransport(callback))
        clients.append(transport)
        monkeypatch.setattr(openai, 'OpenAI', lambda **kw: original(
            **kw, http_client=transport, max_retries=0))

    yield install
    for client in clients:
        client.close()


def test_explicit_child_debug_is_private_only_during_translation(
        backend_client, caplog):
    def backend(request):
        for name in names:
            logging.getLogger(name).debug('fixture-wire-secret')
        return httpx2.Response(401, json={'error': {
            'message': 'fixture-error-secret'}},
            headers={'X-Fixture': 'fixture-header-secret'})

    backend_client(backend)
    names = ('openai._base_client', 'httpcore.http11', 'httpx2', 'httpcore2.http11')
    before = {name: logging.getLogger(name).level for name in names}
    try:
        for name in names:
            logging.getLogger(name).setLevel(logging.DEBUG)
        with caplog.at_level(logging.DEBUG):
            translator = LLMTranslator(
                'http://fixture.invalid/v1?key=fixture-query-secret',
                'fixture-model', 'fixture-key')
            assert translator.available() is False
            with TestClient(create_app(object(), ServerConfig(), translator)) as api:
                response = api.post('/v1/translate', json={
                    'text': 'fixture-text-secret', 'lang': 'en', 'spans': []})
            assert response.status_code == 503
            assert all(marker not in caplog.text for marker in (
                'fixture-wire-secret', 'fixture-header-secret',
                'fixture-query-secret', 'fixture-text-secret',
                'fixture-error-secret'))
            logging.getLogger('httpcore.http11').debug('outside-translation')
            assert 'outside-translation' in caplog.text
    finally:
        for name, level in before.items():
            logging.getLogger(name).setLevel(level)


def test_constructor_preserves_stricter_logger_policy():
    names = ('openai', 'httpx', 'httpcore', 'httpx2', 'httpcore2')
    before = {name: logging.getLogger(name).level for name in names}
    try:
        for name in names:
            logging.getLogger(name).setLevel(logging.ERROR)
        translator = LLMTranslator('http://fixture.invalid/v1', 'model', 'key')
        translator._client.close()
        assert all(logging.getLogger(name).level == logging.ERROR
                   for name in names)
    finally:
        for name, level in before.items():
            logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize('headers', [
    'Authorization: Bearer fixture-secret',
    'authorization: Bearer fixture-secret',
    'X-Other: ok\n AUTHORIZATION : Bearer fixture-secret',
])
def test_ambient_authorization_is_rejected_without_values(monkeypatch, headers):
    monkeypatch.setenv('OPENAI_CUSTOM_HEADERS', headers)
    with pytest.raises(ValueError) as error:
        LLMTranslator('http://fixture.invalid/v1', 'model', 'configured-key')
    assert 'fixture-secret' not in ''.join(traceback.format_exception(error.value))
    assert os.environ['OPENAI_CUSTOM_HEADERS'] == headers


@pytest.mark.parametrize('url', [
    'http://fixture-user-secret:fixture-pass-secret@fixture.invalid/v1',
    'http://fixture.invalid:fixture-port-secret/v1',
])
def test_bad_url_has_value_free_traceback(url):
    with pytest.raises(ValueError) as error:
        LLMTranslator(url, 'model', 'configured-key')
    rendered = ''.join(traceback.format_exception(error.value))
    assert all(marker not in rendered for marker in (
        'fixture-user-secret', 'fixture-pass-secret', 'fixture-port-secret'))
    assert error.value.__suppress_context__


def test_configured_key_reaches_both_requests_with_other_ambient_headers(
        monkeypatch, backend_client):
    monkeypatch.setenv('OPENAI_CUSTOM_HEADERS', 'X-Other: fixture')
    paths = []

    def backend(request):
        assert request.headers['authorization'] == 'Bearer configured-key'
        paths.append(request.url.path)
        if request.url.path == '/v1/models':
            return httpx2.Response(200, json={'object': 'list', 'data': []})
        return httpx2.Response(200, json={'choices': [
            {'message': {'content': 'translation'}}]})

    backend_client(backend)
    translator = LLMTranslator('http://fixture.invalid/v1', 'model',
                               'configured-key')
    assert translator.available()
    assert translator.translate('hello', 'en', []).translation == 'translation'
    assert paths == ['/v1/models', '/v1/chat/completions']


@pytest.mark.parametrize('body', [
    '<html>fixture-secret</html>', {}, {'choices': []},
    {'choices': [{'message': {'content': {'secret': 'fixture-secret'}}}]},
    {'choices': [{'message': {'content': None, 'extra': 'fixture-secret'}}]},
    {'choices': [{'message': {'extra': 'fixture-secret'}}]},
])
def test_malformed_success_returns_safe_503(backend_client, caplog, body):
    def backend(request):
        if isinstance(body, str):
            return httpx2.Response(200, text=body)
        return httpx2.Response(200, json=body)

    backend_client(backend)
    translator = LLMTranslator('http://fixture.invalid/v1', 'model', 'key')
    with TestClient(create_app(object(), ServerConfig(), translator),
                    raise_server_exceptions=False) as api:
        response = api.post('/v1/translate', json={
            'text': 'hello', 'lang': 'en', 'spans': []})
    assert response.status_code == 503
    assert 'fixture-secret' not in caplog.text + response.text


def test_empty_completion_string_remains_valid(backend_client):
    backend_client(lambda request: httpx2.Response(200, json={
        'choices': [{'message': {'content': ''}}]}))
    translator = LLMTranslator('http://fixture.invalid/v1', 'model', 'key')
    with TestClient(create_app(object(), ServerConfig(), translator)) as api:
        response = api.post('/v1/translate', json={
            'text': 'hello', 'lang': 'en', 'spans': []})
    assert response.status_code == 200
    assert response.json()['translation'] == ''


@pytest.mark.parametrize('body,expected', [
    ({'extra': 'fixture-page-secret'}, False),
    ({'object': 'list', 'data': None, 'extra': 'fixture-page-secret'}, False),
    ({'object': 'list', 'data': 'fixture-page-secret'}, False),
    ({'object': 'list', 'data': []}, True),
    ({'object': 'list', 'data': [{'id': 'fixture', 'object': 'model'}]}, True),
])
def test_model_list_basic_shape_controls_availability(
        backend_client, caplog, body, expected):
    backend_client(lambda request: httpx2.Response(200, json=body))
    translator = LLMTranslator('http://fixture.invalid/v1', 'model', 'key')
    with TestClient(create_app(object(), ServerConfig(), translator)) as api:
        response = api.get('/v1/translate/status')
    assert response.status_code == 200
    assert response.json() == {'enabled': True, 'available': expected}
    assert 'fixture-page-secret' not in caplog.text + response.text
