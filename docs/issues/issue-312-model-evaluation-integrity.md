# 모델 평가 provenance와 K-fold 완전성 검증을 강화한다

## 배경·목표

보안 감사 [#304](https://github.com/groovallstar/ner-pipeline/issues/304)에서
확정한 SEC-006과 SEC-007을 수정한다. 선택한 그룹 키의 행별 값을 데이터 지문에
결속하고, validity gate가 완전하고 서로 대응하는 K-fold 산출물만 비교하도록
fail-closed 검증을 추가한다.

- GitHub 이슈: [#312](https://github.com/groovallstar/ner-pipeline/issues/312)
- 감사 근거: [#304](https://github.com/groovallstar/ner-pipeline/issues/304)
- Pull Request: [#313](https://github.com/groovallstar/ner-pipeline/pull/313)

## 범위·제약

- `dataset_fingerprint()`에 선택한 그룹 키의 행별 값을 포함한다.
- 학습 CLI와 배포 패키징 재검증이 실제 그룹 키를 지문 계산에 전달한다.
- 그룹 키를 명시적으로 사용하지 않는 행 단위 분할은 기존 지문을 유지한다.
- 새 grouped 지문과 기존 grouped run의 옛 지문이 불일치하면 호환 fallback 없이
  거부한다. 지문 세대가 없는 legacy run끼리의 비교 금지는 이번 범위에 포함하지
  않는다.
- validity gate는 선언한 fold 수, 실제 fold index 집합, 디렉터리와 metrics의
  `fold_index`, 모든 fold의 평가 기준, pooled `n_folds`를 검증한다.
- 불완전하거나 어긋난 비교 입력은 `INVALID`와 구체적인 사유를 반환한다.
- 관련 없는 평가 기준, 임계값, 모델 품질 수치와 데이터는 변경하지 않는다.
- 출력·예외 메시지는 영어로, docstring과 주석은 한국어로 작성한다.

## 완료 기준

- 그룹 값만 달라진 데이터가 같은 지문으로 통과하지 않는다.
- 그룹 키가 없는 행 단위 분할의 기존 지문 동작을 유지한다.
- 불완전하거나 index가 어긋난 K-fold 산출물이 validity gate에서 `PASS`하지 않는다.
- 모든 fold의 평가 기준과 pooled fold 수 불일치를 `INVALID`로 판정한다.
- 기존의 완전하고 대응하는 K-fold 비교 동작을 유지한다.
- 직접 영향 테스트, `tests/ner` 전체 테스트와 Ruff가 통과한다.
- 최종 변경에 대한 독립 코드 리뷰를 수행하고 필요한 지적을 반영한다.

## 검증 방법

- `uv run pytest tests/ner/classifier/test_data_utils.py -q`
- `uv run pytest tests/ner/scripts/test_build_ner_prod.py -q`
- `uv run pytest tests/ner/test_validity.py -q`
- `uv run pytest tests/ner -q`
- `uv run ruff check src/ner tests/ner`
- `git diff --check`

## 현재 상태

- 브랜치: `feat/issue-312-model-evaluation-integrity`
- 분기 기준: `origin/develop`의
  `ac163452e38cf3afdc787d362fc8e66c6bb2411e`
- PR 대상: `develop`
- 진행: SEC-006·007 구현과 전체 NER 테스트·Ruff를 완료했다. 독립 코드 리뷰와
  1차 재검토의 Important 5건·Minor 1건을 모두 수정했고, 최종 재검토는
  Critical·Important·Minor 0건과 `Ready to merge: Yes`로 통과했다. 원격 작업
  브랜치와 PR #313을 게시하고 이슈 #312에 결과·검증·남은 작업을 반영했다.

## 결정 이력

- 2026-10-20: SEC-006과 SEC-007은 모델 평가 provenance라는 같은 목표를
  공유하므로 한 이슈에서 수정한다.
- 2026-10-20: `group_key=None`은 기존 지문을 유지하고, 실제 그룹 키를 선택한
  경우에만 행별 그룹 값을 지문에 추가한다.
- 2026-10-20: 옛 grouped run과 새 grouped 지문 사이에 호환 fallback을 두지
  않는다. 그룹 값을 결속하지 않은 지문을 새 지문과 같은 provenance로 간주하지
  않기 위해서다. 지문 세대가 없는 legacy run끼리의 비교 차단은 별도 스키마
  변경이 필요하므로 이번 범위에서 제외한다.
- 2026-10-20: 구조가 잘못된 비교 입력은 예외로 종료하기보다 기존 validity 계약에
  맞춰 `INVALID`와 판정 근거를 반환한다.

## 결과·검증

- SEC-006: 같은 text·entity·행 순서에서 그룹 값만 바꾼 데이터의 grouped
  fingerprint가 기존에는 같은 값이었으며, 새 테스트가 `TypeError`와 동일 지문으로
  RED가 되는 것을 확인했다. `dataset_fingerprint(rows, group_key)`와 학습 CLI·배포
  재검증 호출자를 수정한 뒤 서로 다른 지문을 기록하도록 했다. `group_key=None`은
  기존 text·gold 지문을 유지한다.
- SEC-007: 선언 `kfold=3`에서 `fold1`이 빠진 run이 기존에는 `PASS`였음을
  재현했다. 디렉터리와 기록 index 불일치, 후속 fold의 RULER 불일치, pooled fold
  수 불일치도 각각 기존 `PASS`를 RED로 확인했다. 실제 index 집합·각 fold의
  `fold_index`와 RULER·pooled `n_folds`를 검사하여 모두 `INVALID`로 바꿨다.
- Golden fixture가 실제 산출물의 `fold_index`를 누락해 11건이 실패한 원인을
  확인하고 fixture에 디렉터리 index를 기록했다. 기존 golden 기대 결과는 변경하지
  않았으며, 구조 오류가 아닌 기존 RULER 불일치의 paired 진단 통계도 유지했다.
- 직접 영향 검사:
  `uv run pytest tests/ner/classifier/test_data_utils.py tests/ner/classifier/test_lang_wiring.py tests/ner/scripts/test_build_ner_prod.py tests/ner/test_validity.py -q`
  최종 결과는 152 passed·종료 0이다.
- 전체 NER 검사: `uv run pytest tests/ner -q` 최종 결과는
  568 passed·종료 0이다.
- 정적 검사: `uv run ruff check src/ner tests/ner` 결과는
  `All checks passed!`·종료 0이다.
- `git diff --check`는 출력 없이 종료 0이다.
- 완료 전 리뷰는 Superpowers `requesting-code-review`의 독립 리뷰 에이전트로
  `origin/develop..ca38361`을 검토했다. Critical 0건, Important 3건, Minor 1건과
  `With fixes` 판정을 받았다.
  - 빈 run·누락 pooled·깨진 JSON·JSON 배열이 예외를 내던 Important는 구조 검사
    단계에서 구체적인 `INVALID` 사유로 변환하고 후속 계산을 중단하도록 수정했다.
  - `fold_index=True`, 후속 `kfold=2.0`, pooled `n_folds=2.0`이 통과하던
    Important는 bool을 제외한 JSON 정수 검증으로 수정했다.
  - `fold+0`과 추가 `foldbad`가 허용·무시되던 Important는 필터링 전 모든
    `fold*` 경로의 정규 이름과 디렉터리 형태를 검사하도록 수정했다.
  - legacy grouped run끼리도 항상 거부한다고 읽히던 Minor 문구는 새·옛 지문
    비호환과 legacy끼리의 세대 판별 한계를 구분하도록 정정했다.
- 1차 재검토는 기존 지적의 해소를 확인한 뒤 Important 2건을 추가로 찾았다.
  `metrics.json`이 없는 추가 `fold2/`가 무시되던 경로는 필터링 전 모든 정규 fold
  디렉터리로 index를 계산하고 각 metrics의 regular file 여부를 검사하도록
  수정했다. metrics가 디렉터리이거나 UTF-8이 손상된 입력에서 발생하던
  `IsADirectoryError`·`UnicodeDecodeError`는 구체적인 `INVALID` 사유로 변환했다.
- 최종 재검토는 `origin/develop..c55ad38` 전체 범위와 앞선 재현을 다시 확인했고,
  Critical·Important·Minor 0건 및 `Ready to merge: Yes`로 판정했다. 전체 NER
  테스트는 구현자가 최신 상태에서 568 passed로 실행했으며, 리뷰어는 직접 영향
  152개와 Ruff·`git diff --check`를 독립 확인했다.
- GPU·실모델·기존 배포 패키지 재생성은 수행하지 않았다. 기존 grouped run의
  legacy 지문은 새 grouped fingerprint와 호환하지 않는 것이 의도한 fail-closed
  동작이다. legacy run끼리 비교하면 지문 세대를 판별할 수 없다는 한계는 유지하며,
  기존 배포 모델의 런타임 파일을 변경하지 않았다.

## 관련 커밋과 남은 작업

- `f6734c6`: 작업 기준을 기록했다.
- `ca38361`: 그룹 지문과 K-fold 완전성 검증을 구현했다.
- `c80d8e6`: 최초 리뷰의 손상 입력·타입·경로 지적을 수정했다.
- `c55ad38`: 1차 재검토의 fold 파일 경계 지적을 수정했다.
- 코드·테스트·문서 구현과 리뷰, 원격 작업 브랜치 게시, PR #313 생성과 이슈 #312
  갱신을 완료했다. PR 병합과 이슈 종료는 수행하지 않았다.
