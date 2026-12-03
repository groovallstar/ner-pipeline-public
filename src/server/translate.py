"""웹 데모 UI용 한국어 번역 서비스 — 마스킹-복원 + 온프렘 LLM 백엔드.

`/v1/ner`·`inference.py` 와 독립된 additive 모듈이다. 입력 원문의 PII span 을
sentinel 로 마스킹해 원문 PII 를 번역기에 노출하지 않고, 번역 후 원본값으로
복원한다. 복원 시 sentinel 생존을 검증하며, 소실된 PII 는 훼손·유출 대신
'부재'로 처리한다(graceful degrade — 보존-또는-부재, 절대 훼손 없음). 고유명사
(PER/LOC/ORG/PROD/EVT)는 마스킹하지 않고 프롬프트 지시로 한글 음차한다.

PII 탐지는 이 모듈이 하지 않는다 — 호출자(웹 페이지)가 `/v1/ner` 결과 span 을
그대로 넘기고, 여기서는 그중 PII 라벨만 마스킹 대상으로 고른다.

sentinel 은 `【PII{nonce}_{i}】` 형식이다. lenticular bracket(벤치 생존율
100%)에 **프로세스별 랜덤 nonce** 를 더해, 자연 텍스트의 `【重要】`·`【N】`
표기는 물론 sentinel 형식 자체와의 우연·의도적 충돌까지 사실상 배제한다 —
nonce 는 출력에 남지 않아 클라이언트가 알 수 없으므로, 복원의 전역 문자열
치환이 원문의 sentinel-형식 텍스트를 덮어쓰는 오염을 막는다. 복원·잔여 제거는
이 nonce 형식만 대상으로 한다.

"""
from __future__ import annotations

import logging
import os
import re
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx2

logger = logging.getLogger(__name__)


_BACKEND_LOG_SCOPE = ContextVar('translation_backend_logs', default=False)
_BACKEND_LOG_NAMES = ('openai', 'httpx', 'httpcore', 'httpx2', 'httpcore2')


def _is_backend_logger(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + '.')
               for prefix in _BACKEND_LOG_NAMES)


class _BackendLogFilter(logging.Filter):
    """현재 번역 호출의 SDK 진단만 막고 다른 호출의 로그 정책은 보존한다."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (_BACKEND_LOG_SCOPE.get() and
                    _is_backend_logger(record.name))


_BACKEND_LOG_FILTER = _BackendLogFilter()


@contextmanager
def _private_backend_logs():
    """발신 로거와 현재 출력 핸들러 양쪽에서 하위 DEBUG도 차단한다."""
    loggers = list(logging.Logger.manager.loggerDict.values())
    handlers = set(logging.getLogger().handlers)
    for current in loggers:
        if (isinstance(current, logging.Logger) and
                _is_backend_logger(current.name)):
            current.addFilter(_BACKEND_LOG_FILTER)
            handlers.update(current.handlers)
    for handler in handlers:
        handler.addFilter(_BACKEND_LOG_FILTER)
    token = _BACKEND_LOG_SCOPE.set(True)
    try:
        yield
    finally:
        _BACKEND_LOG_SCOPE.reset(token)


def _validate_backend_config(base_url: str) -> None:
    """인증 우선순위를 바꾸는 외부 입력과 잘못된 URL을 값 없이 거부한다."""
    try:
        url = httpx2.URL(base_url)
        if url.scheme not in ('http', 'https') or not url.host or url.userinfo:
            raise ValueError
    except (httpx2.InvalidURL, ValueError):
        raise ValueError('Invalid translation backend URL configuration') \
            from None
    for line in os.environ.get('OPENAI_CUSTOM_HEADERS', '').splitlines():
        name, separator, _ = line.partition(':')
        if separator and name.strip().lower() == 'authorization':
            raise ValueError(
                'Authorization in OPENAI_CUSTOM_HEADERS is not supported '
                'for translation')


def _log_backend_error(operation: str, exc: Exception) -> None:
    """upstream 본문·URL 대신 오류 종류와 숫자 상태만 기록한다."""
    status = getattr(exc, 'status_code', None)
    logger.warning('translation backend %s failed error_type=%s status=%s',
                   operation, type(exc).__name__,
                   status if isinstance(status, int) else None)


# 마스킹(원문 그대로 보존) 대상 = canonical PII 5종. 고유명사는 마스킹하지
# 않고 번역기가 한글 음차한다.
PII_LABELS = frozenset({'DAT', 'EMAIL', 'PHONE', 'ID_NUM', 'CREDIT_CARD'})

# sentinel 접두 — 프로세스별 랜덤 nonce. 클라이언트가 예측·재현할 수 없어
# 원문을 만들어 충돌시키는 게 불가능하다.
_SENTINEL_TAG = f'PII{secrets.token_hex(3)}_'
# 번역 대상 언어와 그 한국어 이름(프롬프트에 박힌다). **NER 지원 언어와
# 다르다** — 이 엔드포인트는 "한국어로 번역"이라 ko 입력은 대상이 없다.
# 이름이 곧 자격이라 `TRANSLATABLE_LANGS` 를 여기서 유도한다: 프롬프트에
# 넣을 이름이 없는 언어는 번역할 수단이 없다는 뜻이므로, 목록을 따로 두면
# 한쪽만 늘어나 조용히 어긋난다.
LANG_NAME = {'ja': '일본어', 'vi': '베트남어', 'en': '영어'}
TRANSLATABLE_LANGS = frozenset(LANG_NAME)

_PROMPT_TEMPLATE = (
    '다음 {lang_name} 문장을 한국어로 번역하세요.\n'
    '규칙:\n'
    '1) 문장에 있는 【…】 형태의 자리표시자(예: 【PII…】)는 '
    '위치와 형태를 절대 바꾸지 말고 그대로 두세요.\n'
    '2) 인물·지명·조직·제품명 등 고유명사는 한글로 음차하세요.\n'
    '3) 번역문만 출력하고 설명은 하지 마세요.\n\n'
    '문장: {text}'
)


# sentinel 을 감싸는 괄호 — lenticular bracket 은 벤치 생존율 100% 다.
_SENTINEL_LEFT = '【'
_SENTINEL_RIGHT = '】'
# 우리 표기의 sentinel 만 잡는다 — nonce 를 포함하므로 자연 텍스트의 `【重要】`
# 는 걸리지 않는다.
_SENTINEL_RE = re.compile(
    rf'{re.escape(_SENTINEL_LEFT)}{re.escape(_SENTINEL_TAG)}'
    rf'(\d+){re.escape(_SENTINEL_RIGHT)}')


class TranslationUnavailable(Exception):
    """번역 백엔드 미가용 — 비활성·엔드포인트 실패·타임아웃."""


@dataclass
class TranslationResult:
    """번역 결과 + PII 보존 회계.

    dropped_pii > 0 이면 그 PII 는 출력에서 '부재'(훼손·유출 아님)다.
    """

    lang: str
    translation: str
    masked_pii: int
    restored_pii: int
    dropped_pii: int


def _sentinel(i: int) -> str:
    """sentinel 토큰 문자열(프로세스 nonce 포함)."""
    return f'{_SENTINEL_LEFT}{_SENTINEL_TAG}{i}{_SENTINEL_RIGHT}'


def _mask(text: str,
          spans: List[dict]) -> tuple[str, Dict[int, str]]:
    """PII 라벨 span 을 sentinel 로 치환한다(오른쪽부터, offset 보존).

    반환: (마스킹된 텍스트, {sentinel_id: 원본 PII 문자열}). PII 가 없으면
    원문과 빈 매핑을 그대로 돌려준다. PII span 은 비중첩·범위 내여야 하며
    (`/v1/ner` 은 비중첩 span 만 생성), 위반 시 `ValueError` 를 올린다 —
    겹치는 span 을 그대로 마스킹하면 원본 슬라이스가 어긋나 PII 조각이
    번역기에 노출될 수 있으므로 방어적으로 거절한다.
    """
    pii = sorted((s for s in spans if s.get('label') in PII_LABELS),
                 key=lambda s: s['start_char'])
    prev_end = 0
    for s in pii:
        start, end = s['start_char'], s['end_char']
        if not (0 <= start < end <= len(text)):
            raise ValueError('pii span out of text bounds')
        if start < prev_end:
            raise ValueError('overlapping pii spans')
        prev_end = end
    id2val: Dict[int, str] = {
        i: text[s['start_char']:s['end_char']] for i, s in enumerate(pii)
    }
    masked = text
    # 오른쪽(뒤) span 부터 치환해야 앞쪽 offset 이 밀리지 않는다.
    for i in reversed(range(len(pii))):
        s = pii[i]
        masked = (masked[:s['start_char']] + _sentinel(i)
                  + masked[s['end_char']:])
    return masked, id2val


def _restore(translated: str,
             id2val: Dict[int, str]) -> tuple[str, int, int]:
    """sentinel 을 원본 PII 로 복원한다.

    반환: (복원된 텍스트, 복원 성공 수, 소실 수). 번역 중 사라진 sentinel 은
    복원하지 못하며(그 PII 는 부재), 남은 무매핑·환각 sentinel(우리 형식
    `【PII\\d+】`)만 제거한다 — 입력에 원래 있던 `【N】` 자연 표기는 건드리지
    않는다.
    """
    out = translated
    restored = 0
    for i, value in id2val.items():
        token = _sentinel(i)
        if token in out:
            out = out.replace(token, value)
            restored += 1
    dropped = len(id2val) - restored
    # 매핑에 없는 잔여 sentinel(환각·부분 소실)은 화면 노이즈이므로 제거한다.
    # 우리 형식(nonce 포함)만 대상이라 자연 텍스트의 `【N】` 은 보존된다.
    out = _SENTINEL_RE.sub('', out)
    return out, restored, dropped


class LLMTranslator:
    """온프렘 LLM(OpenAI 호환)로 마스킹-복원 번역을 수행한다."""

    def __init__(self, base_url: str, model: str,
                 api_key: Optional[str] = None, timeout_s: float = 30.0,
                 temperature: float = 0.0,
                 max_tokens: int = 2048) -> None:
        _validate_backend_config(base_url)
        # SDK 최초 import가 명시적으로 설정된 더 엄격한 레벨을 낮추지 않는다.
        levels = {name: logging.getLogger(name).level
                  for name in _BACKEND_LOG_NAMES}
        from openai import OpenAI
        for name, level in levels.items():
            current = logging.getLogger(name)
            if level and current.level < level:
                current.setLevel(level)
        try:
            with _private_backend_logs():
                self._client = OpenAI(base_url=base_url,
                                      api_key=api_key or 'none',
                                      timeout=timeout_s)
        except (httpx2.InvalidURL, ValueError):
            raise ValueError('Invalid translation backend configuration') \
                from None
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        logger.info('LLMTranslator ready')

    def available(self) -> bool:
        """번역 백엔드(vLLM 등) liveness — 짧은 타임아웃으로 1회 확인한다.

        웹 UI 가 페이지 로드 시 번역 버튼 활성 여부를 정하는 데 쓴다(폴링 아님).
        모델 목록 조회가 성공하면 가용으로 본다.
        """
        try:
            with _private_backend_logs():
                page = self._client.models.list(timeout=3.0)
                if not isinstance(page.data, list):
                    raise ValueError('Invalid model list response')
            return True
        except Exception as exc:  # noqa: BLE001 - 미가용을 False 로 흡수
            _log_backend_error('availability check', exc)
            return False

    def translate(self, text: str, lang: str,
                  spans: List[dict]) -> TranslationResult:
        """원문을 마스킹→번역→복원해 한국어 결과를 낸다.

        LLM 호출 실패·타임아웃은 `TranslationUnavailable` 로 올린다. span 이
        비정상(겹침·범위 밖)이면 `_mask` 가 `ValueError` 를 올린다.
        """
        masked, id2val = _mask(text, spans)
        prompt = _PROMPT_TEMPLATE.format(
            lang_name=LANG_NAME.get(lang, lang), text=masked)
        try:
            with _private_backend_logs():
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{'role': 'user', 'content': prompt}],
                    temperature=self._temperature, max_tokens=self._max_tokens,
                )
                content = resp.choices[0].message.content
                if not isinstance(content, str):
                    raise ValueError('Invalid completion content')
                raw = content.strip()
        except Exception as exc:  # noqa: BLE001 - 백엔드 오류를 한 종류로 흡수
            # upstream 본문을 예외 메시지나 로그로 전달하지 않는다.
            _log_backend_error('translation', exc)
            raise TranslationUnavailable('translation backend unavailable') \
                from None
        restored, n_ok, n_drop = _restore(raw, id2val)
        if n_drop:
            logger.warning('translation dropped %d/%d PII sentinel(s)',
                           n_drop, len(id2val))
        return TranslationResult(
            lang=lang, translation=restored,
            masked_pii=len(id2val), restored_pii=n_ok, dropped_pii=n_drop,
        )


# 실효 기본값 — config 는 "안 준 것"을 None 으로 남겨야 하므로(§config)
# 기본값은 여기서 넣는다.
DEFAULT_TIMEOUT_S = 30.0


def _validate(config) -> None:
    """번역 활성 설정을 기동 시점에 검증한다.

    설정만 보고 무엇을 부르는지 알 수 있어야 하므로 기본값으로 때우지 않고
    기동을 실패시킨다. 특히 `BASE_URL` 에 기본값을 두면, 그 포트에 떠 있는
    다른 모델을 조용히 번역기로 쓰게 된다.
    """
    if not config.translate_model:
        raise ValueError(
            'NER_SERVER_TRANSLATE_MODEL is required when translation is '
            'enabled')
    if not config.translate_base_url:
        raise ValueError(
            'NER_SERVER_TRANSLATE_BASE_URL is required when translation is '
            'enabled')


def build_translator(config):
    """config 로 translator 를 구성한다. 비활성이면 None(엔드포인트는 503).

    활성이면 원격 OpenAI 호환 엔드포인트를 부르는 `LLMTranslator` 하나이며,
    설정 결함은 기동 시점에 올린다.
    """
    if not getattr(config, 'translate_enabled', False):
        return None
    _validate(config)
    timeout_s = config.translate_timeout_s
    return LLMTranslator(
        base_url=config.translate_base_url, model=config.translate_model,
        api_key=config.translate_api_key,
        timeout_s=DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s,
    )
