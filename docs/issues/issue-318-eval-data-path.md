# JA·VI 배포 평가 기본 경로를 gov-rnd로 변경

## 배경·목표

사용자가 JA·VI 평가 셸 스크립트의 데이터 경로 변경을 요청하고, 하드코딩된
경로의 코드 수정을 승인했다. 추가 인자 없이 새 데이터 위치를 사용한다.

## 범위·제약

- 두 Python 평가 진입점의 model·test·thresholds 기본 경로를
  `/data/gov-rnd/ner/{ja,vi}`로 변경한다. 셸 래퍼는 기존 인자 전달을 유지한다.
- CLI의 명시적 경로 지정과 평가 로직은 유지한다.
- 서버·패키징·데이터 로더 변경과 데이터 이동은 포함하지 않는다.
- 기존 스테이징 문서 두 개는 다른 작업이며 수정하거나 커밋하지 않는다.

## 완료 기준과 계획

1. 기존 경로 테스트 기대값을 갱신하고 구현 전 실패를 확인한다.
2. 기본 경로와 관련 매뉴얼을 갱신한다.
3. `uv run pytest tests/ner/scripts -q`, 변경 Python 파일의 Ruff 검사,
   두 CLI의 `--help`와 셸 인자 전달을 확인한다.
4. 리뷰 서브에이전트의 코드 리뷰를 수행하고 지적을 처리한다.

## 결정 이력

- 셸에 경로를 추가하는 제안 대신 Python 기본값을 변경한다. 사용자가 코드
  수정을 허용했고, 이 방식은 셸 실행과 Python 직접 실행의 기본값을 일치시킨다.
- 브랜치는 `feat/issue-318-eval-data-path`, 기준과 PR 대상은 `develop`이다.
  `git fetch origin develop` 성공 후 로컬 develop과 원격의 차이는 0/0이었다.
  분기 기준은 `b13ac150a46f52e0e7c2de8a124e4f64f8f8708d`이다.

## 현재 상태

- 구현·검증·코드 리뷰를 완료했다. 사용자가 커밋·푸시·PR 생성을 승인했다.
- GitHub 이슈: <https://github.com/groovallstar/ner-pipeline/issues/318>
- 이 작업 문서를 구현과 함께 커밋·푸시한다. 게시 결과와 PR·커밋 링크는
  연결된 GitHub 이슈에 기록한다.

## 결과·검증

- 새 경로에서 JA·VI 모델 설정·가중치·test 파일의 존재를 확인했다.
- 실제 모델 추론과 전체 데이터 평가는 이번 기본 경로 변경 검증에 포함하지 않는다.
- 구현 전 `uv run pytest tests/ner/scripts/test_eval_vi_ner_test.py -q`에서
  새 기본 경로 기대값으로 1 failed, 4 passed를 확인했다.
- 구현 후 `uv run pytest tests/ner/scripts -q`: 24 passed, skip 없음.
- `uv run ruff check src/ner/scripts/eval_ja_ner_test.py
  src/ner/scripts/eval_vi_ner_test.py tests/ner/scripts/test_eval_vi_ner_test.py`:
  통과했다.
- 두 Python 스크립트의 `uv run python <script> --help`와 두 셸 래퍼의
  `bash <wrapper> --help`: 모두 종료 코드 0으로 통과했다.
- `uv run python`에서 `runpy`로 두 CLI를 실행하고 `argparse`의 실제
  파싱 결과를 검사했다. 모델 로딩 직전에 종료하여 JA·VI 각각의 세 기본
  경로와 명시적 `/tmp` 경로 재정의가 모두 적용되는 것을 확인했다.
- JA의 새 thresholds 파일은 존재한다. VI에는 없으며 기존 구현의
  임계값 없는 raw 평가 동작을 유지한다.
- `git diff --check`: 통과했다. 공용 로직 변경이 아니므로 전체 NER·서버
  테스트와 GPU 추론은 실행하지 않았다.
- `requesting-code-review` 스킬의 리뷰 서브에이전트
  (`gpt-6.1-sol`, `medium`)가 최종 코드와 문서를 검토했다. 기능상 지적은
  없었다. 작업 기록 갱신 지적 1건은 반영 후 재검토에서 해소를 확인했다.
- 완료 기준 1~4를 충족했다. 서버 등 제외 범위의 기존 경로는 유지되며,
  실제 모델 평가 성공을 주장하지 않는다.
