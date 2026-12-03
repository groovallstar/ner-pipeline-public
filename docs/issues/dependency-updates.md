# Python 의존성 보안 및 호환성 업데이트

첨부된 12월 1일 점검을 기준으로 PyPI, PyTorch cu130 색인 및 OSV를 다시 조회한다. 로컬 작업만 요청받아 원격 이슈를 만들지 않고 작업 기록을 이 파일에 둔다. 분기 기준은 origin/develop의 55f6964이며 작업 브랜치는 feat/dependency-updates이다.

보안 패키지, ML·CUDA, 웹·개발 도구 순으로 잠금을 갱신하고 Python 3.13에서 설치, 기능 검사, 전체 테스트, 린트, 빌드 및 최종 권고 조회로 확인한다. 코드 동작이나 운영 방법이 바뀌면 관련 문서를 검토한다.

## 잠금과 호환성

보안 그룹은 `uv lock -P certifi -P aiohttp -P filelock -P fsspec -P urllib3 -P accelerate -P datasets -P multidict -P setuptools`로 해결했다. datasets 5.2.0이 aiohttp 의존성을 제거하여 multidict도 빠졌다. 이후 torch, numpy, transformers, protobuf, sentencepiece를 함께 갱신하고 나머지 후보에는 `uv lock --upgrade`를 적용했다. Python 3.13과 명시적 cu130 색인은 유지했다. [datasets 릴리스](https://github.com/huggingface/datasets/releases/tag/5.2.0)

OpenAI SDK 3의 기본 전송 계층이 HTTPX2로 바뀌었다. 번역 서버도 같은 URL 파서와 예외 타입을 사용하도록 직접 의존성을 선언하고, 번역 호출 동안 새 전송 계층의 로그를 필터링한다. 리뷰에서 지적된 HTTPS 시스템 CA 기본값과 certifi 번들을 선택하는 방법을 [운영 문서](../manual/server-implementation.md)에 기록했다. [SDK 3.0 변경 기록](https://github.com/openai/openai-python/releases/tag/v3.0.0)

다음은 잠금에서 버전이 달라진 전체 패키지다.

| 패키지 | 변경 전 | 변경 후 |
|---|---|---|
| accelerate | 1.14.0 | 1.16.0 |
| annotated-doc | 0.0.4 | 0.0.7 |
| anyio | 4.14.2 | 4.16.0 |
| certifi | 2026.7.22 | 2026.11.20 |
| charset-normalizer | 3.4.9 | 3.5.3 |
| click | 8.4.2 | 8.5.1 |
| cuda-bindings | 13.3.1 | 13.5.0 |
| cuda-pathfinder | 1.6.0 | 1.9.1 |
| datasets | 5.0.0 | 5.2.0 |
| fastapi | 0.140.0 | 0.165.0 |
| filelock | 3.32.0 | 4.3.2 |
| fsspec | 2026.4.0 | 2026.9.0 |
| hf-xet | 1.5.2 | 1.8.0 |
| httpx | 0.28.1 | 0.29.0 |
| huggingface-hub | 1.24.0 | 2.5.0 |
| idna | 3.18 | 3.20 |
| iniconfig | 2.3.0 | 2.3.1 |
| jiter | 0.16.0 | 0.19.0 |
| joblib | 1.5.3 | 1.6.0 |
| markdown-it-py | 4.2.0 | 4.3.0 |
| markupsafe | 3.0.3 | 3.0.4 |
| narwhals | 2.24.0 | 2.30.0 |
| networkx | 3.6.1 | 3.7 |
| numpy | 2.5.1 | 2.5.5 |
| nvidia-cudnn-cu13 | 9.20.0.48 | 9.24.0.43 |
| nvidia-nccl-cu13 | 2.29.7 | 2.30.7 |
| nvidia-nvjitlink | 13.3.33 | 13.5.37 |
| openai | 2.48.0 | 3.62.2 |
| packaging | 26.2 | 26.4 |
| pandas | 3.0.5 | 3.1.2 |
| pluggy | 1.6.0 | 1.7.0 |
| protobuf | 7.36.1 | 7.36.2 |
| pyarrow | 25.0.0 | 26.0.1 |
| pydantic | 2.13.4 | 2.14.4 |
| pydantic-core | 2.46.4 | 2.50.5 |
| pygments | 2.20.0 | 2.21.0 |
| pytest | 9.1.1 | 9.2.0 |
| python-dateutil | 2.9.0.post0 | 4.0.0 |
| pyyaml | 6.0.3 | 6.0.4 |
| regex | 2026.7.19 | 2026.12.2 |
| ruff | 0.16.0 | 0.17.6 |
| scikit-learn | 1.9.0 | 1.9.1 |
| scipy | 1.18.0 | 1.18.1 |
| sentencepiece | 0.2.2 | 0.2.3 |
| setuptools | 83.0.0 | 84.2.1 |
| starlette | 1.3.1 | 1.10.0 |
| threadpoolctl | 3.6.0 | 3.8.0 |
| tokenizers | 0.22.2 | 0.23.3 |
| torch | 2.13.0+cu130 | 2.14.1+cu130 |
| tqdm | 4.69.1 | 4.70.1 |
| transformers | 5.14.1 | 5.25.1 |
| triton | 3.7.1 | 3.8.0 |
| typer | 0.27.0 | 0.29.3 |
| typing-inspection | 0.4.2 | 0.4.5 |
| tzdata | 2026.3 | 2026.6 |
| urllib3 | 2.7.0 | 2.8.0 |
| uvicorn | 0.51.0 | 0.55.0 |
| xxhash | 3.8.1 | 4.1.0 |

추가한 전이 패키지는 cloudpickle, httpcore2, httpx2-jsfetch, kernels, opentelemetry-api, tomlkit, truststore이며, httpx2는 직접 의존성으로 추가했다. 빠진 패키지는 aiohappyeyeballs, aiohttp, aiosignal, attrs, distro, frozenlist, multidict, propcache, six, yarl이다.

PyPI의 torch 2.15.0은 프로젝트 cu130 색인에 cp313 휠이 없어 2.14.1+cu130을 사용한다. torch 및 cuda-toolkit이 요구하는 버전에 따라 triton, cuda-toolkit, nvidia-cublas, nvidia-cuda-cupti, nvidia-cuda-nvrtc, nvidia-cuda-runtime, nvidia-cudnn-cu13, nvidia-cufft, nvidia-cufile, nvidia-curand, nvidia-cusolver, nvidia-cusparse, nvidia-cusparselt-cu13, nvidia-nccl-cu13, nvidia-nvshmem-cu13, nvidia-nvtx가 PyPI 최신판보다 낮게 해결됐다. sympy의 mpmath<1.4 제약 때문에 mpmath 1.3.0을 유지했다. [cu130 색인](https://download.pytorch.org/whl/cu130/torch/)

Python 패키지 잠금은 루트에 하나이며 별도 Python 실험 매니페스트는 없다. vLLM 컨테이너는 별도 추론 서비스다. 빌드 백엔드 hatchling은 격리 빌드에서 설치한다.

## 검증

OSV v1/querybatch에 변경 전후의 공개 패키지 이름과 버전을 보냈으며 torch의 로컬 버전 접미사는 제거했다. 이전 105개 중 9개에 권고가 있었고, 변경 후 103개에서는 일치하는 권고가 없었다. PyPI 프로젝트 JSON으로 공개 안정 버전을 대조했다. [OSV API](https://google.github.io/osv.dev/api/) · [PyPI](https://pypi.org/)

| 검사 | 실행 조건과 결과 |
|---|---|
| 설치와 정적 검사 | Python 3.13.12, uv 0.11.3에서 `uv lock --check`, `uv sync --locked`, `uv sync --locked --check`, `uv pip check`, `uv run --locked ruff check`, `git diff --check`가 통과했다. 플랫폼에 설치된 102개 패키지가 일치했다. 초기 다운로드가 재시도되어 cuDNN·NCCL·Triton의 잠금 URL에서 분할 다운로드하고 SHA-256을 검증한 뒤 uv로 설치했다. |
| 패키징 | `uv build --out-dir /tmp/ner-megamouth-build-final`로 sdist와 그 sdist에서 생성한 wheel을 확인했다. |
| 웹·SDK | `uv run --locked pytest -q tests/server/test_translation_security.py tests/server/test_translate.py tests/server/test_deployment_auth.py --tb=short`에서 98개가 통과했다. `uv run --locked python -m server --help` 및 example_client 도움말, 실제 SDK와 루프백 HTTP를 통한 모델 목록 조회도 통과했다. |
| ML·CUDA | GPU 0 RTX A6000, 드라이버 580.159.03에서 torch CUDA 텐서 연산, datasets 레코드 변환, 합성 소형 BERT의 프로젝트 fine_tune 1단계 학습·평가·저장이 통과했다. `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 uv run --locked python /tmp/ner-megamouth-train.py`의 산출물은 `/tmp/ner-megamouth-trainer-e_jzj0wy/run/best`에 보관했다. |
| 전체 테스트 | `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 uv run --locked pytest -q -rs --tb=short`에서 970개가 통과했고 1개가 실패했으며 6개가 skip됐다. 변경하지 않은 pyvi의 정규식 문자열에서 SyntaxWarning 13건이 발생했다. 4개 언어의 배포 모델·strict F1과 로컬 NER 실서버 테스트는 통과했다. |
| 실패 비교 | `test_en_email_probe_strict_recall`은 영어 이메일 단독 문맥 16/18(0.889)로 기준 0.90에 미달했다. 같은 GPU와 동일한 모델(가중치 SHA-256 `08eb71c7aba276f34d02a715d8bec78f6f1ad1dec91c17d2f9a96d4c8730b094`)에서 이전 잠금을 쓰는 `/work/git/ner-pipeline`의 기준 커밋 5f7b3d1로 `uv run --no-sync pytest -q -p no:cacheprovider tests/server/test_en_email_probe.py`를 실행했다. 4개가 통과했고 같은 테스트가 같은 2개 입력에서 실패했다. |
| skip 재검증 | 작업 공간에 data가 없어 빠진 4개 검사는 기존 코퍼스 `/work/git/ner-pipeline/data`를 임시 연결하고 `uv run --locked pytest -q tests/ner/classifier/test_lang_wiring.py::test_default_data_path_exists`로 재실행해 모두 통과했다. 실제 외부 번역을 사용하는 JA·VI 테스트 2개는 전용 설정이 없고 로컬 8081·8082에 서비스가 없어 미검증이다. |
| HTTPS 신뢰 설정 | 잠긴 HTTPX2 라이브러리에 SSL_CERT_FILE을 설정해 생성한 SSL 컨텍스트가 certifi PEM에서 생성한 컨텍스트와 같은 인증서 목록을 제공하는지 확인했다. |

Superpowers requesting-code-review의 첫 리뷰는 HTTPS 기본 신뢰 저장소를 명시하도록 지적했다. httpcore2의 구현과 환경 변수 우선순위를 대조하고 운영 문서에 반영했다. 원격 이슈 생성·푸시·PR·병합은 수행하지 않았다.

수정 후 Superpowers 리뷰 서브에이전트가 동일 기준의 최종 변경을 재검토해 첫 지적이 해결됐으며 추가 지적이 없다고 판정했다. 최종 잠금에 대한 별도 OSV 재조회도 103개 모두 일치하는 권고가 없었다.

## develop 반영

사용자가 로컬 검증 후 develop 반영 및 main 대상 PR 게시를 승인했다. 푸시 전 fetch에서 origin/develop은 기존 검토 기준 55f6964와 같았고 main과 파일 차이가 없었다. 이전 검증의 sdist와 현재 매니페스트·잠금·구현·테스트 6개 파일이 바이트 단위로 일치했다. 잠금·설치 일관성, 린트, 빌드, 번역 관련 테스트 98개 및 OSV 103개 버전 조회를 재실행했다. 모두 통과했고 OSV 일치는 0개였다. 전체 테스트와 Superpowers 리뷰는 위에 기록한 같은 변경의 결과를 재사용했다.
