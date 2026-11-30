"""서버 설정 — 환경변수·기본값 모음.

배포 토폴로지(보류)와 분리해, 런타임 동작만 환경변수로 조정한다. 모든
경로는 `model_root/{lang}/...` 배포 레이아웃(`/data/ner/{lang}/model`,
`/data/ner/{lang}/thresholds.json`)을 따른다.
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple

DEFAULT_MODEL_ROOT = '/data/ner'
SUPPORTED_LANGS: Tuple[str, ...] = ('ja', 'vi', 'ko', 'en')


@dataclass
class ServerConfig:
    """서버 런타임 설정. `from_env()` 로 환경변수에서 구성한다."""

    model_root: str = DEFAULT_MODEL_ROOT
    langs: Tuple[str, ...] = SUPPORTED_LANGS
    max_length: int = 256          # 모델 토큰 한도(초과 시 chunk)
    max_chars: int = 20000         # 요청 1건 텍스트 char 상한
    max_batch: int = 64            # 배치 텍스트 개수 상한
    max_total_chars: int = 100000  # 배치 전체 char 합산 상한(작업량 가드)
    max_body_bytes: int = 2 * 1024 * 1024  # 요청 바디 바이트 상한(전송 가드)
    max_concurrency: int = 8       # 동시 추론 상한(전역 세마포어)
    max_queue: int = 32            # 대기 큐 깊이 상한(초과 시 429)
    acquire_timeout_s: float = 10.0  # 세마포어 대기 타임아웃(초과 429)
    api_key: Optional[str] = None  # loopback 에서만 미설정 허용
    host: str = '127.0.0.1'
    port: int = 8008
    log_level: str = 'INFO'        # 루트 로그 레벨(DEBUG 로 요청별 상세 켬)
    log_file: str = '/tmp/ner-server.log'  # 회전 파일 로그 경로(빈 값=stderr만)
    # 웹 데모 UI용 한국어 번역(additive, 기본 비활성) — /v1/ner 코어와는 독립.
    #
    # 선택 키는 **미설정(None)과 설정을 구별해야** 한다. 기본값을 여기서
    # 채워버리면 "안 준 것"과 "그 값을 준 것"이 같아지므로, None 으로 두고
    # 실효 기본값은 그 값을 아는 쪽(`translate.py`)이 넣는다.
    translate_enabled: bool = False
    translate_model: str = ''      # 활성 시 필수 — "무슨 모델"
    translate_max_concurrency: int = 2  # 번역 동시 in-flight 상한(초과 429)
    translate_base_url: Optional[str] = None  # 활성 시 필수 — 원격 엔드포인트
    translate_api_key: Optional[str] = None   # OpenAI 호환 백엔드 인증 키
    translate_timeout_s: Optional[float] = None  # LLM 호출 타임아웃(초)

    @classmethod
    def from_env(cls) -> 'ServerConfig':
        """`NER_SERVER_*` 환경변수에서 설정을 읽는다(미설정 시 기본값)."""
        def _int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            return int(raw) if raw else default

        def _float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            return float(raw) if raw else default

        def _bool(name: str, default: bool) -> bool:
            raw = os.environ.get(name)
            if raw is None or raw == '':
                return default
            return raw.strip().lower() in ('1', 'true', 'yes', 'on')

        def _opt(name: str) -> Optional[str]:
            """미설정·빈 값이면 None — 설정 여부를 값으로 구별한다."""
            return os.environ.get(name) or None

        def _opt_float(name: str) -> Optional[float]:
            raw = _opt(name)
            return float(raw) if raw is not None else None

        return cls(
            model_root=os.environ.get(
                'NER_SERVER_MODEL_ROOT', DEFAULT_MODEL_ROOT),
            max_length=_int('NER_SERVER_MAX_LENGTH', 256),
            max_chars=_int('NER_SERVER_MAX_CHARS', 20000),
            max_batch=_int('NER_SERVER_MAX_BATCH', 64),
            max_total_chars=_int('NER_SERVER_MAX_TOTAL_CHARS', 100000),
            max_body_bytes=_int('NER_SERVER_MAX_BODY_BYTES', 2 * 1024 * 1024),
            max_concurrency=_int('NER_SERVER_MAX_CONCURRENCY', 8),
            max_queue=_int('NER_SERVER_MAX_QUEUE', 32),
            acquire_timeout_s=_float('NER_SERVER_ACQUIRE_TIMEOUT_S', 10.0),
            api_key=os.environ.get('NER_SERVER_API_KEY') or None,
            host=os.environ.get('NER_SERVER_HOST', '127.0.0.1'),
            port=_int('NER_SERVER_PORT', 8008),
            log_level=os.environ.get('NER_SERVER_LOG_LEVEL', 'INFO'),
            log_file=os.environ.get(
                'NER_SERVER_LOG_FILE', '/tmp/ner-server.log'),
            translate_enabled=_bool('NER_SERVER_TRANSLATE_ENABLED', False),
            translate_model=os.environ.get('NER_SERVER_TRANSLATE_MODEL', ''),
            translate_max_concurrency=_int(
                'NER_SERVER_TRANSLATE_MAX_CONCURRENCY', 2),
            translate_base_url=_opt('NER_SERVER_TRANSLATE_BASE_URL'),
            translate_api_key=_opt('NER_SERVER_TRANSLATE_API_KEY'),
            translate_timeout_s=_opt_float('NER_SERVER_TRANSLATE_TIMEOUT_S'),
        )

    def validate_access(self) -> None:
        """숫자 loopback 주소 이외에는 인증 키를 요구한다."""
        if self.api_key is not None and self.api_key != self.api_key.strip():
            raise ValueError(
                'NER_SERVER_API_KEY must not have leading or '
                'trailing whitespace')
        if self.host not in ('127.0.0.1', '::1'):
            if not self.api_key or not self.api_key.strip():
                raise ValueError(
                    'NER_SERVER_API_KEY is required for non-loopback binding')

    def model_dir(self, lang: str) -> str:
        """언어별 HF 모델 디렉토리 경로."""
        return os.path.join(self.model_root, lang, 'model')

    def thresholds_path(self, lang: str) -> str:
        """언어별 thresholds.json 경로(없을 수 있음 — graceful)."""
        return os.path.join(self.model_root, lang, 'thresholds.json')
