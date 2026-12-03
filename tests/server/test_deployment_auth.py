"""공유 바인딩의 인증과 로컬 개발 기본값을 모델 없이 검증한다."""

import sys
from unittest.mock import Mock

import pytest

from server.app import create_app
from server.config import ServerConfig


def test_default_binding_is_loopback(monkeypatch):
    monkeypatch.delenv('NER_SERVER_HOST', raising=False)
    assert ServerConfig().host == '127.0.0.1'
    assert ServerConfig.from_env().host == '127.0.0.1'


@pytest.mark.parametrize('host', ['0.0.0.0', '::', '192.0.2.1', 'localhost', ''])
@pytest.mark.parametrize('key', [None, '', ' \t'])
def test_shared_app_requires_credentials(host, key):
    with pytest.raises(ValueError, match='NER_SERVER_API_KEY'):
        create_app(Mock(), ServerConfig(host=host, api_key=key))


@pytest.mark.parametrize('host', ['127.0.0.1', '::1'])
def test_loopback_allows_local_development(host):
    assert create_app(Mock(), ServerConfig(host=host)) is not None


def test_shared_app_accepts_credentials():
    assert create_app(Mock(), ServerConfig(
        host='0.0.0.0', api_key='fixture-only')) is not None


def test_cli_validates_host_override_before_loading_models(monkeypatch):
    from server import __main__ as cli

    monkeypatch.delenv('NER_SERVER_API_KEY', raising=False)
    monkeypatch.setattr(sys, 'argv', ['server', '--host', '0.0.0.0'])
    load = Mock(side_effect=AssertionError('must not load models'))
    monkeypatch.setattr(cli.ModelRegistry, 'load', load)
    with pytest.raises(ValueError, match='NER_SERVER_API_KEY'):
        cli.main()
    load.assert_not_called()


def test_translation_key_reaches_models_and_completions(monkeypatch):
    import httpx2
    import openai

    from server.translate import build_translator

    paths = []

    def backend(request):
        assert request.headers['Authorization'] == 'Bearer fixture-only'
        paths.append(request.url.path)
        if request.url.path == '/v1/models':
            return httpx2.Response(200, json={'object': 'list', 'data': []})
        return httpx2.Response(200, json={
            'id': 'fixture', 'object': 'chat.completion', 'created': 0,
            'model': 'fixture-model', 'choices': [{
                'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': '번역문'},
            }],
        })

    client_class = openai.OpenAI
    with httpx2.Client(transport=httpx2.MockTransport(backend)) as transport:
        def client(**kwargs):
            return client_class(**kwargs, http_client=transport)

        monkeypatch.setattr(openai, 'OpenAI', client)
        config = ServerConfig(
            translate_enabled=True, translate_model='fixture-model',
            translate_base_url='http://backend.invalid/v1',
            translate_api_key='fixture-only',
        )
        translator = build_translator(config)
        assert translator.available()
        translator.translate('hello', 'en', [])
    assert paths == ['/v1/models', '/v1/chat/completions']


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
@pytest.mark.parametrize('key', [
    ' fixture-key', 'fixture-key ', '\tfixture-key', 'fixture-key\n',
    '\u2003fixture-key', 'fixture-key\u2003',
])
def test_padded_api_key_rejected_without_silent_trimming(host, key):
    config = ServerConfig(host=host, api_key=key)
    with pytest.raises(ValueError) as error:
        config.validate_access()
    assert 'fixture-key' not in str(error.value)
    assert config.api_key == key
