"""요청 로깅·request-id 미들웨어 테스트 — stub 추론기로 모델 없이 CI 가능.

성공 요청은 DEBUG(기본 INFO 에선 침묵)로만, 거절은 WARNING 으로 남는지와
`X-Request-ID` 에코·생성을 검증한다. caplog 로 레벨·문구·필드를 확인한다.
"""

import logging

from fastapi.testclient import TestClient

from server.app import create_app
from server.config import SUPPORTED_LANGS, ServerConfig
from server.inference import ModelUnavailable
from server.request_log import _REASONS

# 미지원 언어 픽스처 — 이 파일이 자기 전제를 스스로 단언한다.
_UNSUPPORTED_LANG = 'th'
assert _UNSUPPORTED_LANG not in SUPPORTED_LANGS

_MW_LOGGER = 'server.request_log'


class StubRegistry:
    """결정적 stub — 첫 단어를 PER span 으로 반환(로그 필드 검증용)."""

    def __init__(self, unavailable=()):
        self._unavailable = set(unavailable)

    def predict(self, text, lang, apply_threshold=True):
        if lang in self._unavailable:
            raise ModelUnavailable(f'model for lang {lang!r} is not loaded')
        first = text.split(' ', 1)[0] if text else ''
        return [] if not first else [{
            'label': 'PER', 'start_char': 0, 'end_char': len(first),
            'text': first, 'score': 1.0}]

    def predict_batch(self, texts, langs, apply_threshold=True):
        return [self.predict(t, lang, apply_threshold)
                for t, lang in zip(texts, langs)]

    def health(self):
        return {'status': 'ok', 'langs': {}}


def _client(registry=None, config=None):
    return TestClient(create_app(registry or StubRegistry(),
                                 config or ServerConfig()))


# --- request-id 헤더 ---

def test_request_id_generated_on_success():
    """응답에 X-Request-ID 가 실린다(요청에 없으면 생성)."""
    r = _client().post('/v1/ner', json={'text': 'Alice x', 'lang': 'vi'})
    assert r.status_code == 200
    assert r.headers.get('x-request-id')  # 비어있지 않은 값


def test_request_id_echoed_when_provided():
    """수신 X-Request-ID 는 그대로 에코된다(추적 연속성)."""
    r = _client().post('/v1/ner', json={'text': 'Alice x', 'lang': 'vi'},
                       headers={'x-request-id': 'trace-42'})
    assert r.headers.get('x-request-id') == 'trace-42'


def test_request_id_on_rejection():
    """거절 응답(413 등)에도 X-Request-ID 가 실린다."""
    cfg = ServerConfig(max_batch=1)
    r = _client(config=cfg).post('/v1/ner', json={
        'texts': ['a', 'b'], 'lang': 'vi'})
    assert r.status_code == 413
    assert r.headers.get('x-request-id')


# --- 성공 요청: DEBUG 에서만, INFO 에선 침묵 ---

def test_success_silent_at_info(caplog):
    """기본 레벨(INFO)에서 성공 요청은 미들웨어 로그를 남기지 않는다."""
    with caplog.at_level(logging.INFO, logger=_MW_LOGGER):
        r = _client().post('/v1/ner', json={'text': 'Alice x', 'lang': 'vi'})
    assert r.status_code == 200
    assert [rec for rec in caplog.records if rec.name == _MW_LOGGER] == []


def test_success_single_logged_at_debug(caplog):
    """DEBUG 에서 단일 성공은 lang·batch·entities·rid 를 한 줄로 남긴다."""
    with caplog.at_level(logging.DEBUG, logger=_MW_LOGGER):
        _client().post('/v1/ner', json={'text': 'Alice x', 'lang': 'vi'})
    line = _one(caplog, _MW_LOGGER)
    assert line.levelno == logging.DEBUG
    msg = line.getMessage()
    assert 'status=200' in msg and 'lang=vi' in msg
    assert 'batch=1' in msg and 'entities=1' in msg and 'rid=' in msg


def test_success_batch_logged_at_debug(caplog):
    """DEBUG 에서 배치 성공은 batch 개수·entities 합·언어 요약을 남긴다."""
    with caplog.at_level(logging.DEBUG, logger=_MW_LOGGER):
        _client().post('/v1/ner', json={
            'texts': ['aa x', 'bb y', 'cc z'], 'lang': 'vi'})
    msg = _one(caplog, _MW_LOGGER).getMessage()
    assert 'batch=3' in msg and 'entities=3' in msg and 'lang=vi' in msg


# --- 거절: WARNING 상시 + reason 태그 ---

def test_reject_bad_request_warns(caplog):
    """400(잘못된 lang) → WARNING reason=bad_request."""
    with caplog.at_level(logging.INFO, logger=_MW_LOGGER):
        r = _client().post('/v1/ner',
                           json={'text': 'a', 'lang': _UNSUPPORTED_LANG})
    assert r.status_code == 400
    line = _one(caplog, _MW_LOGGER)
    assert line.levelno == logging.WARNING
    assert 'rejected' in line.getMessage() and 'reason=bad_request' in \
        line.getMessage()


def test_reject_payload_too_large_warns(caplog):
    """413(배치 초과) → WARNING reason=payload_too_large."""
    cfg = ServerConfig(max_batch=1)
    with caplog.at_level(logging.INFO, logger=_MW_LOGGER):
        _client(config=cfg).post('/v1/ner', json={
            'texts': ['a', 'b'], 'lang': 'vi'})
    assert 'reason=payload_too_large' in _one(caplog, _MW_LOGGER).getMessage()


def test_reject_model_unavailable_warns(caplog):
    """503(미로드 언어) → WARNING reason=model_unavailable."""
    reg = StubRegistry(unavailable=('vi',))
    with caplog.at_level(logging.INFO, logger=_MW_LOGGER):
        r = _client(registry=reg).post('/v1/ner',
                                       json={'text': 'a', 'lang': 'vi'})
    assert r.status_code == 503
    assert 'reason=model_unavailable' in _one(caplog, _MW_LOGGER).getMessage()


def test_reject_unauthorized_warns(caplog):
    """401(API-key 불일치) → WARNING reason=unauthorized."""
    cfg = ServerConfig(api_key='secret')
    with caplog.at_level(logging.INFO, logger=_MW_LOGGER):
        r = _client(config=cfg).post('/v1/ner',
                                     json={'text': 'a', 'lang': 'vi'})
    assert r.status_code == 401
    assert 'reason=unauthorized' in _one(caplog, _MW_LOGGER).getMessage()


def test_reason_table_pins_overload_and_unavailable():
    """상태→사유 매핑 고정(429 는 HTTP 로 재현 어려워 표로 pin)."""
    assert _REASONS[429] == 'overloaded'
    assert _REASONS[503] == 'model_unavailable'


# --- 파일 로그 (NER_SERVER_LOG_FILE) ---

def test_file_logging_writes(tmp_path):
    """log_file 설정 시 로그가 회전 파일에도 기록된다."""
    from server import __main__ as entry
    log_file = tmp_path / 'ner.log'
    cfg = ServerConfig(log_level='INFO', log_file=str(log_file))
    with _restored_root_handlers():
        entry._configure_logging(cfg)
        logging.getLogger(_MW_LOGGER).warning('probe rid=zzz')
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert log_file.exists()
        assert 'probe rid=zzz' in log_file.read_text(encoding='utf-8')


def test_file_logging_disabled_when_empty():
    """빈 log_file 이면 파일 핸들러를 추가하지 않는다(stderr 만)."""
    from server import __main__ as entry
    root = logging.getLogger()
    before = list(root.handlers)
    with _restored_root_handlers():
        entry._configure_logging(ServerConfig(log_file=''))
        added = [h for h in root.handlers if h not in before]
        assert not any(isinstance(h, logging.FileHandler) for h in added)


class _restored_root_handlers:
    """블록 동안 루트에 추가된 핸들러를 종료 시 제거(테스트 오염 방지)."""

    def __enter__(self):
        self._before = list(logging.getLogger().handlers)
        return self

    def __exit__(self, *exc):
        root = logging.getLogger()
        for handler in list(root.handlers):
            if handler not in self._before:
                root.removeHandler(handler)
                handler.close()
        return False


def _one(caplog, name):
    """지정 로거의 유일한 레코드를 돌려준다(정확히 1건 가정)."""
    recs = [rec for rec in caplog.records if rec.name == name]
    assert len(recs) == 1, f'expected 1 record, got {len(recs)}'
    return recs[0]


def test_path_controls_are_escaped_in_request_log(caplog):
    """인코딩된 개행·제어문자도 로그에서는 한 줄로 추적할 수 있다."""
    with caplog.at_level(logging.WARNING, logger=_MW_LOGGER):
        response = _client().get('/missing%0A%0D%09%1B%C2%85%E2%80%A8tail')
    assert response.status_code == 404
    msg = _one(caplog, _MW_LOGGER).getMessage()
    assert all(char.isprintable() for char in msg)
    assert '/missing' in msg and 'tail' in msg
    assert r'\n' in msg and r'\r' in msg


def test_request_id_controls_cannot_inject_logs_or_response_headers(caplog):
    """헤더에서 온 제어문자는 응답과 로그에서 같은 안전한 ID로 바뀐다."""
    with caplog.at_level(logging.WARNING, logger=_MW_LOGGER):
        response = _client().get('/missing', headers={
            'X-Request-ID': b'trace\n\r\t\x1b\x85tail'})
    assert response.status_code == 404
    rid = response.headers['x-request-id']
    assert rid.isprintable()
    assert rid.startswith('trace') and rid.endswith('tail')
    assert 'rid=' + rid in _one(caplog, _MW_LOGGER).getMessage()


def test_long_path_log_is_bounded_without_changing_response(caplog):
    """긴 미존재 URL이 로그 한 줄을 무한히 늘리지 않는다."""
    with caplog.at_level(logging.WARNING, logger=_MW_LOGGER):
        response = _client().get('/' + 'x' * 20000,
                                 headers={'X-Request-ID': 'trace-42'})
    assert response.status_code == 404
    assert response.headers['x-request-id'] == 'trace-42'
    msg = _one(caplog, _MW_LOGGER).getMessage()
    assert len(msg) < 2200
    assert '...' in msg and 'rid=trace-42' in msg


def test_request_id_existing_length_limit_is_preserved():
    response = _client().get('/missing', headers={'X-Request-ID': 'x' * 1000})
    assert response.headers['x-request-id'] == 'x' * 64


def test_expanded_controls_remain_bounded(caplog):
    """이스케이프가 길이를 늘려도 로그와 응답 ID 상한을 유지한다."""
    with caplog.at_level(logging.WARNING, logger=_MW_LOGGER):
        response = _client().get('/' + '%1B' * 3000, headers={
            'X-Request-ID': b'\x1b' * 64})
    assert response.status_code == 404
    rid = response.headers['x-request-id']
    assert len(rid) <= 64 and rid.isprintable()
    msg = _one(caplog, _MW_LOGGER).getMessage()
    assert len(msg) < 2200 and msg.isprintable()
    assert 'rid=' + rid in msg


def test_truncated_request_id_is_valid_for_h11_response():
    import h11

    original = b'x' * 63 + b' tail'
    h11.Request(method='GET', target='/', headers=[
        (b'host', b'testserver'), (b'x-request-id', original)])
    response = _client().get('/missing', headers={'X-Request-ID': original})
    h11.Response(status_code=response.status_code, headers=response.headers.raw)
    assert response.headers['x-request-id'] == 'x' * 63


def test_invisible_combining_mark_is_escaped(caplog):
    with caplog.at_level(logging.WARNING, logger=_MW_LOGGER):
        _client().get('/missing%CD%8Fend')
    msg = _one(caplog, _MW_LOGGER).getMessage()
    assert '\u034f' not in msg
    assert r'\u034f' in msg
