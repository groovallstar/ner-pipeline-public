# 4. 분류 — canonical 10종 평면 BERT 파인튜닝

> **이 단계가 하는 일**: 증강·검증을 통과한 canonical 10종 평면 JSONL로
> BERT 토큰 분류기를 파인튜닝하고 char-offset span F1로 평가한다.
> **대상 코드**: `src/ner/classifier/`
> **산출**: `results/classifier/{ja,vi,ko,en}/`(best 모델 + `metrics.json` +
> `thresholds.json`)

### 책임 경계

- **포함**: 데이터 로딩(JSONL contract 소비) / wordpiece 정렬·BIO 변환 /
  HF Trainer 래퍼 / span 디코드 / 메트릭 산출 / 신뢰도 임계값 / 오류 분석
- **제외**: 데이터 증강, 라벨러, 평가용 LLM 백엔드, HF Hub 업로드, 추론
  서빙(서빙은 `src/server/`)
- **결합도**: 얕음 — augmenters와 import 결합 없이 파일(JSONL)만 소비.
  `src/ner/metrics`만 공용 import(단계 1 라벨러와 동일 함수).

### 전체 흐름

입력 JSONL이 토크나이즈·분할·학습·평가를 거쳐 배포 산출물이 된다(각 노드의
괄호가 상세 섹션).

```mermaid
flowchart LR
    IN["입력 데이터<br/>JSONL 10종 (§1)"] --> TOK["토큰화 + BIO 라벨 정렬<br/>모델별 3갈래 (§2)"]
    TOK --> SPLIT["데이터 나누기<br/>3분할 / K-fold / 원문<br/>그룹 (§3)"]
    SPLIT --> TRAIN["모델 학습 (§4)"]
    TRAIN --> EVAL["평가 · span F1로 채점<br/>(§5)"]
    EVAL --> THR["신뢰도 임계값 조정 (§6)"]
    THR --> OUT["결과물 저장·배포 (§8)"]
```

## 목차

1. [입력 계약·라벨 셋](#1-입력-계약라벨-셋)
2. [토크나이저 3-way 분기 (JA/VI 핵심)](#2-토크나이저-3-way-분기-javi-핵심)
3. [데이터 분할](#3-데이터-분할)
4. [학습](#4-학습)
5. [평가](#5-평가)
6. [신뢰도 임계값 운영점](#6-신뢰도-임계값-운영점)
7. [오류 분석·K-fold pooling](#7-오류-분석k-fold-pooling)
8. [산출물·배포](#8-산출물배포)
9. [언어별 분기 요약](#9-언어별-분기-요약)
10. [CLI·테스트](#10-cli테스트)

---

## 1. 입력 계약·라벨 셋

augmenters 출력(단계 2)을 그대로 소비한다.

```jsonl
{"text": "...",
 "entities": [{"label":"PER","start_char":0,"end_char":3,"text":"..."}],
 "id": "..."}
```

- `label` ∈ canonical 10종, `start_char`/`end_char`는 반-개구간 `[start,end)`
- `data_utils.load_jsonl`이 라벨이 canonical 10종 안에 있는지 검증, 위반 시
  `ValueError`

### 라벨 셋 — BIO 21-class

`build_label_maps()`가 canonical 10종을 BIO로 펼친다: `O` + 10×`B-` +
10×`I-` = **21 labels**.

```
O
B-PER  I-PER    B-LOC I-LOC    B-ORG I-ORG    B-PROD I-PROD  B-EVT I-EVT
B-DAT  I-DAT    B-EMAIL I-EMAIL  B-PHONE I-PHONE  B-ID_NUM I-ID_NUM
B-CREDIT_CARD I-CREDIT_CARD
```

단일 출처: `docs/manual/data/canonical-entity-schema.md`.

---

## 2. 토크나이저 3-way 분기 (JA/VI 핵심)

**JA·VI가 갈리는 핵심 지점.** slow tokenizer는 `offset_mapping`을 지원하지
않아 char-span을 수동 정렬해야 한다. `encode_row`(`data_utils.py`)가
토크나이저 capability로 분기한다:

```python
if getattr(tokenizer, 'is_fast', False):
    enc, offs = _encode_vi(...)        # fast 경로 (lang 무관)
elif _is_phobert(tokenizer):
    enc, offs = _encode_phobert(...)   # PhoBERT 전용
else:
    enc, offs = _encode_ja(...)        # JA slow (BertJapanese)
```

| 분기 | 조건 | 모델 예 | 정렬 방식 | 의존성 |
|---|---|---|---|---|
| **fast** | `tokenizer.is_fast` | XLM-R, mmBERT, DeBERTa-V3, RoBERTa | `return_offsets_mapping=True` + `_trim_offset`. 바이트 BPE 는 앞 공백·공백류 정규화 | — |
| **PhoBERT** | `_is_phobert` | vinai/phobert | pyvi 단어분절 → 단어별 BPE, 단어 char-span | `pyvi` |
| **JA slow** | 그 외 slow | tohoku-nlp/bert-base-japanese-v3 | `tokenize()` → `text.find()` greedy, `##` strip | `fugashi`+`unidic-lite` |

### fast 경로 — offset trim (`_trim_offset`)

SentencePiece 계열이 char-offset을 어긋나게 하는 두 경우를 교정한다:

1. DeBERTa-V3는 `▁` 토큰 offset에 **선행 공백**을 포함시켜 entity 첫 토큰
   start가 1 작아진다.
2. 다국어 SentencePiece는 숫자형 entity 끝과 문장부호를 한 토큰으로
   병합한다(`'568.'` → 끝이 경계 초과).

선행 공백 + 후행 `.`/`,`(`_TRAIL_PUNCT`)를 trim하면 토크나이저 무관하게
정렬되고, 이미 분리하는 XLM-R 계열엔 사실상 no-op이다. `)`·`:` 등은 entity에
정당히 포함될 수 있어 trim 대상에서 제외.

**trim 결과가 비면 원래 offset을 돌려준다.** 토큰이 공백·문장부호만으로
이뤄지면 trim이 그것을 통째로 지워 길이 0이 되는데, 아래 포함 검사가 양끝을
포함하므로 길이 0 조각은 entity가 *끝나는* 지점에서 조건을 통과한다 — entity
밖 문장부호가 entity 안으로 라벨되는 것이다. 원래 offset을 유지하면 그 조각이
entity 밖 char를 들고 있어 검사에서 떨어지고, entity가 문장부호로 끝나는
경우(`Inc.`)에도 마지막 char가 살아 있어 gold 라벨을 디코드했을 때 원래
span이 복원된다. 애초에 길이 0인 offset(토크나이저가 연속 공백 자리에 주는
것)과 `(0,0)` 특수토큰은 그대로 둔다.

### 바이트 BPE 의 앞 공백과 공백류 정규화

en 의 RoBERTa 는 바이트 BPE 다. 이 방식은 공백 뒤 단어에 `Ġ` 표지를 붙여, 같은
단어라도 앞에 공백이 있는지에 따라 다른 토큰으로 쓴다. 개행·탭은 `Ċ`·`ĉ`, 연속
공백의 여분은 단독 `Ġ` 로 따로 된 토큰이 된다. 학습 문장은 단어 사이가 공백 한
칸이라 이 모양들을 거의 보지 못한다. 그래서 그 자리의 주소가 앞쪽을 잃은 채
잡혔다. `r.patel@bluepine.io` 하나만 넣으면 `patel@bluepine.io` 가 나왔다.

두 장치로 첫 단어와 공백류 뒤 단어를 문중과 같은 토큰으로 맞춘다.

- **앞 공백** — 학습·포장·분석이 `load_tokenizer` 로 토크나이저를 열고, 바이트
  BPE 는 `add_prefix_space=True` 로 연다. 포장이 이 설정을 `model/` 에 저장하므로
  서버는 코드 변경 없이 같은 토큰을 받고, 옛 패키지는 옛 설정대로 돈다. 바이트
  BPE 인지는 pre-tokenizer 가 `ByteLevel` 인지로 가린다. `add_prefix_space` 속성은
  SentencePiece 계열에도 있어 판별에 쓰지 않는다.
- **공백류 정규화** — 인코딩 직전에 앞뒤 공백을 떼고 공백류 연속을 공백 한 칸으로
  접은 텍스트를 넣은 뒤 offset 을 원문 위치로 되돌린다(`canonical_whitespace`).
  en 코퍼스에는 개행·탭이 없고 연속 공백은 카드번호 표기(`5291  8884 …`) 안에만
  있어, 접어도 학습 분포 밖으로 나가는 입력이 없다. 이 정규화를 토크나이저 파일이
  아니라 코드에 두는 것은 transformers v5 가 파일의 커스텀 normalizer 를 다시 로드할
  때 버리기 때문이다. 서버의 청크 분할은 원문으로 토큰을 센다. 접으면 토큰이 줄기만
  하므로 원문 셈이 한도를 넉넉하게 지킨다.

두 장치 모두 바이트 BPE 에만 걸린다. ko 의 WordPiece 는 공백 모양을 토큰에 새기지
않고, SentencePiece 계열의 입력은 그대로다.

문장부호 바로 뒤(`<alice@…`, `mailto:alice@…`)는 토크나이저로 풀지 않는다. 그 앞에
공백을 끼우면 뒤따르는 모든 단어(`(Seoul)`, `"The`)의 토큰이 함께 바뀐다. 이 자리는
학습 코퍼스가 맡는다([2. 증강](2-augmentation.md) §EMAIL 붙은 문맥).

### BIO 라벨 부여 (`_bio_labels_from_offsets`)

토큰 span `[s,e)`가 entity span `[es,ee)`에 **완전히 포함**되면 그 entity
라벨 부여, 직전 토큰이 동일 entity면 `I-`, 아니면 `B-`. `(s,e)=(0,0)`
특수토큰은 `-100`(loss ignore).

> DeBERTa-V3는 정렬은 정상이나 표준 레시피 학습 실패로 벤치 제외(리포트
> 참조). 실제 토크나이저 round-trip 검증은 `tests/.../test_encode.py`.

---

## 3. 데이터 분할

`data_utils.py`가 네 분할 전략을 제공한다.

| 함수 | 용도 | 비고 |
|---|---|---|
| `split_train_valid_test` | 기본 3-way(80/10/10) | unit shuffle 후 test/valid/train |
| `split_kfold_stratified` | 층화 K-fold 교차검증 | PROD/EVT 보유로 층화 |
| `split_holdout_deploy` | 배포용 단일 분할 | n_test 홀드아웃 + 적격 필터 |
| `validate_group_key` | 그룹 키 사전 검증 | 고유 키·필드 부재·null 거부 (학습 전) |

셋 다 `group_key`로 형제 행(한 원문 파생 다행)을 한 split에 묶는다.
`_build_units`가 공용 unit 구성을 담당한다.

### 3-way 기본 분할

unit shuffle → 앞 test, 다음 valid, 나머지 train. 같은 seed면 결정적. 기본
`valid_ratio=0.1, test_ratio=0.1, seed=42`. test는 학습/모델선택 어디에도
노출되지 않고 최종 span F1 측정에만 쓴다(valid는 epoch best 선택용).
`group_key=None`이면 unit=행 1개라 기존 행 단위 분할과 bit-for-bit 동일.

### 층화 K-fold (`--kfold N --fold-index K`)

PROD/EVT 보유 여부로 층화해 N개 fold에 라운드로빈 배정. test=fold K,
valid=fold (K+1)%N, train=나머지. `fold_index`를 0..N-1로 돌리면 모든 행이
정확히 한 번 test에 등장. `N≥3` 필수. fold 모드는 test 예측을
`test_predictions.json`으로 저장 → `kfold_pool` 입력. `--no-stratify`로
층화를 꺼서 label-invariant 분할(층화 효과 before/after 비교용)을 만들 수
있다.

### 누출-free 분할 (`--group-key`, 필수)

합성 PII 주입과 재라벨은 한 원문에서 여러 행을 파생시킨다(형제 행). 행 단위
분할은 형제가 train·test로 갈려 누출이 생긴다. `--group-key <필드>`는 같은
값을 공유하는 행을 한 **unit**으로 묶어 통째로 한 split에 배정 → split
단계에서 누출이 구조적으로 불가능. **3-way·K-fold 두 경로 모두 적용된다.**

`--group-key`는 필수이며, 형제가 없으면 `none`을 명시한다. 그룹 키의 이름은
데이터셋마다 다르다(KO `id`·VI `orig`·JA `id`) — 코드가 못 박을 수 없다.
고유한 필드를 선언하면 그룹 보호가 no-op이 되면서 누출 카운터는 0을 내므로,
`validate_group_key`가 학습 전에 거부한다(더 강하게 묶는 후보 필드 탐지).

`none`이면 누출 카운터는 `0`이 아니라 `null`(미측정)로 기록되고,
`validity.compare`는 이를 `INVALID`로 판정한다. 발견·정량·가드
상세는 [3. 검증 §3B](3-verification.md#3b-측정-무결성--cross-fold-누출-차단).

> **BC**: `group_key=None`(기본)이면 unit=행 1개라 기존 행 단위 분할과
> bit-for-bit 동일(같은 seed → 동일 결과).

### 배포용 홀드아웃 (`split_holdout_deploy`)

한 모델을 만들어 고정 test로 최종 점검하는 배포 시나리오용(K-fold는 교차검증
추정). `test_require_types`(예: canonical 전체 → 빈 샘플 제외)·
`test_min_context_words`(엔티티+1~2단어 단편 제외)로 test 적격을 거른다.
`group_key`로 원문 누출도 차단.

> 현재 `split_holdout_deploy`는 **라이브러리 함수**다 — `python -m
> ner.classifier` CLI에는 연결돼 있지 않고(테스트·외부 호출용), 본 학습 CLI는
> `split_train_valid_test`·`split_kfold_stratified`를 쓴다.

---

## 4. 학습

`train_eval.fine_tune()` — HF `Trainer` 래퍼. best 모델을 `output_dir/best`에
저장(선택 기준 valid `eval_loss`, 낮을수록 좋음).

```python
elapsed, best_dir = fine_tune(
    model_name=..., train_features=..., eval_features=...,
    label2id=..., id2label=..., output_dir=...,
    epochs=5, batch_size=16, lr=5e-5,
    class_weights=None,
    precision='fp16', train_seed=None,
)
```

주요 `TrainingArguments`: `eval_strategy='epoch'`, `save_strategy='epoch'`,
`load_best_model_at_end=True`, `metric_for_best_model='eval_loss'`,
`save_total_limit=1`.

### WeightedTrainer — class-weighted CE

`WeightedTrainer`(Trainer 서브클래스)가 class-weighted cross-entropy를
적용한다(`class_weights=None`이면 표준 CE와 동일). `boundary_weights_tensor`로
`B-`/`I-`/`O` 토큰별 weight를 줘 entity 경계 학습을 강조할 수 있고, CLI
`--boundary-b-weight`/`--boundary-i-weight`로 노출된다(미지정 시 1.0 = 표준
CE).

### 재현성·정밀도

- `train_seed`(기본 `None`): `None`이면 헤드 init을 시드하지 않는 기존
  동작(BC). 값을 주면 모델 생성 *전에* `set_seed`로 헤드 init·dropout·셔플을
  고정해 재현 가능한 run. `from_pretrained`의 새 분류 헤드 random init이
  Trainer 내부 `set_seed`보다 먼저 일어나므로 여기서 시드해야 헤드까지 제어.
- GPU FP 비결합에 따른 seed-내 잔여 비결정성(loss ~1e-4)은 effect size 대비
  무시 가능 — 비교는 양 팔을 같은 `train_seed`로 고정하거나 multi-seed
  paired로 본다.
- `precision`: `fp16`(기본) / `bf16`(DeBERTa 계열 권장). 학습 설정·
  `train_seed`·`precision`은 `metrics.json`에 기록.

### fold 붕괴 (희귀·분할의존)

10-fold 일부 분할에서 koelectra가 드물게(~0.3~3%) 학습 붕괴(F1≈0). 검증된
근본 수정은 없고, F1≈0 fold만 `train_seed`를 바꿔 재실행한다(full-determinism은
붕괴를 막지 못하고 재현만 하며 ~1.9× 비용이라 비채택). 상세:
`docs/issues/issue-146-electra-fold-collapse.md`.

---

## 5. 평가

`train_eval.evaluate_model()` — best 모델 로드 → predict → BIO decode →
strict + relaxed span F1.

```mermaid
flowchart TD
    M["가장 좋은 모델을<br/>불러온다<br/>(float32로 — 반정밀도의<br/>수치 오류를 피하려고)"]
    M --> FW["문장을 모델에 넣어<br/>토큰마다 라벨을 예측한다"]
    FW --> DEC["토큰 라벨(BIO)을<br/>이어붙여<br/>엔티티 span으로<br/>되돌린다 (문자 위치<br/>포함)"]
    DEC --> P["예측 span<br/>(종류 · 시작 · 끝 ·<br/>신뢰도)"]
    G["정답 span<br/>(종류 · 시작 · 끝)"] --> CMP
    P --> CMP["예측과 정답 span을 맞춰<br/>F1 계산<br/>strict(정확 일치) ·<br/>relaxed(부분 겹침) 두<br/>방식"]
```

| 메트릭 | 매칭 | 비고 |
|---|---|---|
| **strict** | `(start, end, type)` 정확 일치 | 게이트 측정 default |
| **relaxed** | type 일치 + char-offset overlap 시 0.5점 | SemEval'13 Partial |

- 주 메트릭은 **char-offset span F1**(`metrics.span_metrics`) — **단계 1
  LLM 라벨러와 동일 함수**라 LLM·BERT 결과를 직접 비교 가능.
- per-entity: 10종 각각 micro-F1·precision·recall·support.
- `return_spans=True`면 `gold_spans_list`/`pred_spans_list` 추가(kfold
  pooled 평가용), `capture_timing=True`면 load/infer 초.
- 실험 간 per-entity F1 변화가 노이즈인지 실측인지는 `validity`로
  판정한다 — 재학습 없이 기존 `fold*/metrics.json`·`pooled_metrics.json`만
  읽는다. 세 축: **같은 자**(비교 가능성)·**누출**·**노이즈 밴드**.
- **같은 자(비교 가능성)**: `RULER = (lang, data_fingerprint, kfold,
  group_key, seed, stratify)`. `data_fingerprint`는 데이터 내용의 순서 민감
  해시라 **경로가 아니라 test gold와 선택한 그룹 값의 정체성**을 비교한다.
  경로가 같아도 gold나 그룹 값이 바뀌면 지문이 달라 비교 거부(INVALID)하고,
  경로만 rename 하면 통과한다. 그룹 키가 없는 명시적 행 단위 분할은 기존
  text·gold 지문을 유지한다. 새 grouped 지문은 그룹 값을 결속하지 않은 legacy
  지문과 호환되지 않으며, 배포 재검증과 새·옛 run 비교에서 fallback 없이
  거부한다. 지문 자체에는 세대 표기가 없어 legacy run끼리의 비교만으로는 그룹
  결속 여부를 판별할 수 없다. gold나 그룹 값을 바꾼 뒤 옛 값과 비교하려면
  **옛 모델을 새 데이터로 재채점**해 같은 새 지문의 baseline을 만든다.
  seed·stratify는 fold 멤버십을 정하므로 자에 포함한다(paired 비교의 전제).
- **K-fold 완전성**: 선언한 `kfold`와 실제 `fold0..fold{k-1}` index 집합,
  각 디렉터리의 `metrics.json.fold_index`, 모든 fold의 RULER,
  `pooled_metrics.json.n_folds`가 모두 일치해야 한다. 일부 fold만 있거나 index가
  어긋난 run은 위치 순서로 짝짓지 않고 INVALID로 거부한다.
- **누출**: pooled 의 그룹 단위 cross-fold 카운터가 신뢰 근거(`leak_check_basis`
  ∈ group·orig)로 센 0 일 때만 통과. 미측정·약한 근거는 INVALID, 관측된 누출은
  근거가 약해도 FAIL(§3B).
- **노이즈 밴드**: 점추정 = pooled per-entity F1 Δ(리포트 헤드라인과 일치),
  밴드 = band_k × σ. σ 는 σ_repro override 있으면 그것, 없으면 σ_fold(fold 간
  표준편차). Δ 가 밴드 밖이면 magnitude gain/regression. 타깃이 올라도 다른
  엔티티가 밴드 밖 회귀면 FAIL.
- **방향 일관성 게이트(조이기 전용)**: magnitude gain 이라도 후보가 fold 승률
  2/3 미만이면 한 fold 가 pooled 를 끌어올린 것으로 보고 INCONCLUSIVE 로 내린다.
  gain 을 내릴 뿐 절대 올리지 않고 regression 은 안 건드려 false PASS 를 못
  만든다. paired-SEM 밴드로 좁히지 않는 이유: SEM 은 fold 별 Δ 가 일정하면 0 으로
  붕괴하고, k-fold Δ 는 iid 가 아니라 분산을 과소추정해 anticonservative 하다 —
  넓은 σ_fold 는 노이즈 게이트에겐 안전한 방향이다.
- **σ_repro 는 수요기반**으로만 측정한다 — 판정이 `INCONCLUSIVE`이고 그 후보를
  **실제로 채택**할 때만 GPU 를 쓴다. cheap-first: 대표 fold 하나를 시드 M회
  (`--train-seed`) 재학습해 학습 노이즈부터 잡고, 부족할 때 전체로 올린다.
  측정한 σ_repro 는 `variance repro --out` 로 setup 당 한 번 캐시하고 이후
  `compare --sigma-repro <cache>` 로 재사용한다.

### decode_bio_to_spans

BIO id 시퀀스 + char offsets → `{type,start,end}` span. 연속한 동일 offset은
첫 서브워드 라벨을 따른다. 같은 라벨의 후속 B/I는 이어 붙이고 충돌 라벨은
무시한다. `B-` 누락된 `I-`는 새 span 시작으로 관용 처리하며 직전 span도
보존한다. `confs`를
주면 각 span에 `score`(구성 토큰 신뢰도 평균 conf_mean)를 부착(임계값 fit/apply용,
미입력 시 score 키 없음 → BC).

충돌하여 제외한 서브워드의 점수는 평균에 포함하지 않는다. 디코딩 규칙이 다른
과거 점수와 직접 비교하지 않으며, 비교할 때는 같은 디코더로 다시 평가한다.

### merge_email_fragments

디코드한 span 에서 공백 없이 이어진 EMAIL 조각을 한 span 으로 합친다. 서브워드
마다 따로 구간을 받는 토크나이저(en 의 RoBERTa, ko 의 WordPiece)는 주소의 한
서브워드만 O 로 떨어져도, 같은 주소 안에서 B 가 다시 나와도 주소를 여러 span
으로 낸다(`alice42@example.com` → `al` + `42@example.com`). 이메일에는 공백이
없으므로 사이에 공백이 없는 두 EMAIL 조각은 같은 주소이고, 사이의 O 글자까지
덮어 합친다. vi(PhoBERT)는 한 단어의 서브워드가 모두 단어 전체 구간을 받아 애초에
조각나지 않는다.

사이에 공백이 있거나, 합친 결과에 `@` 가 둘 이상이거나(쉼표로 붙여 쓴 주소
목록), 두 조각 사이에 다른 엔티티가 있으면 합치지 않는다. 합친 span 의 `score`
는 조각 중 가장 낮은 값이다. 학습 평가(`evaluate_model`)·서버 추론·오류 분석이
디코드 직후, 임계값보다 먼저 이 함수를 부른다.

---

## 6. 신뢰도 임계값 운영점

`--fit-threshold`: 학습 후 valid에서 NER 4종(ORG/LOC/EVT/PROD) **클래스별
신뢰도 임계값**을 greedy(overall P·R≥`--threshold-target`, 기본 0.93)로 찾아
`thresholds.json`에 저장하고 test에 적용한 운영점을 `metrics.json`의
`confidence_threshold` 블록에 기록한다. **opt-in·default OFF** — 미지정 시
기존 동작과 완전 동일(BC), `overall`/`overall_strict`는 항상 임계값 미적용
baseline으로 보존.

- 신뢰도 = span 토큰 max-softmax 평균(conf_mean). 저신뢰 예측이 FP에
  편중돼 있어 임계값으로 그 꼬리를 잘라 리콜 여유를 정밀도로 바꾼다.
- **모델 개선이 아니라 운영점** — baseline F1 천장은 불변. 임계값은 모델
  종속이라 재학습 시 반드시 재-fit(하드코딩 금지).
- 코드: `confidence_threshold.py`(`fit_thresholds` greedy / `apply_thresholds`
  / `save_thresholds`·`load_thresholds`).

```bash
python -m ner.classifier --lang ja --fit-threshold
python -m ner.classifier --lang ja --confidence-thresholds path/to/thresholds.json
```

---

## 7. 오류 분석·K-fold pooling

### error_analysis.py

test-set 오답을 추출해 **BOUNDARY / TYPE_MISMATCH / MISS / HALLUCINATION**로
분류하고 사람 검수용 stratified 샘플을 뽑는다. 두 입력 경로: (1) 단일 모델
추론(`--model-path`), (2) K-fold pooled 예측 재진단(`--from-predictions
--fold-dirs ...`, 재추론 없이 fold별 `test_predictions.json` 소비).

```bash
python -m ner.classifier.error_analysis --model-path results/classifier/ja/best ...
```

### kfold_pool.py

fold별 test 예측을 합쳐 **pooled span F1**을 산출하고 원문(`orig`) 단위
cross-fold 누출을 사후 검증한다(누출 시 `ValueError`, `--allow-cross-fold-leak`로
카운트만). 누출 가드 상세는 [3. 검증 §3B](3-verification.md#3b-측정-무결성--cross-fold-누출-차단).

```bash
python -m ner.classifier.kfold_pool \
    --fold-dirs results/classifier/ja_sweep/<실험>/fold{0..9}
```

---

## 8. 산출물·배포

```
results/classifier/{ja,vi,ko,en}/
├── best/            # best 체크포인트 (HF model dir)
├── checkpoint-*/    # 중간 (save_total_limit=1)
├── metrics.json     # 학습 설정 + overall/per-entity strict·relaxed F1
│                    #   (+--fit-threshold 시 confidence_threshold 블록)
└── thresholds.json  # --fit-threshold 시 per-class 임계값 + meta
```

### JA 출하 (deploy)

학습은 CLI(`python -m ner.classifier`)에 흡수하고 배포 추론만 분리한다
(별도 `train_*` 스크립트 없음). issue-262 재출하에 쓴 조건은 다음과 같다 —
`--group-key id` 는 그 뒤 들어온 누출 가드가 행 단위 분할을 거부하기 때문이고,
임계값은 모델 종속이라 같은 run 에서 다시 fit 한다.

```bash
python -m ner.classifier --lang ja --group-key id --seed 1 --train-seed 1 \
    --valid-ratio 0.1 --test-ratio 0.019 \
    --boundary-b-weight 1.5 --boundary-i-weight 1.2 \
    --fit-threshold --threshold-target 0.93 \
    --output-dir results/classifier/ja/<run>
python src/ner/scripts/build_ner_prod.py --run-dir results/classifier/ja/<run> --lang ja
cp results/classifier/ja/<run>/thresholds.json /data/ner/ja/thresholds.json
```

포장 스크립트는 `thresholds.json` 을 옮기지 않는다. 옮기지 않으면 옛 임계값이
번들에 남아 새 모델에 걸리므로 위처럼 손으로 덮어쓴다.

VI 는 백본이 CLI 기본값과 다르다. `--model-name` 을 빠뜨리면 `xlm-roberta-base` 로
학습돼 배포 백본과 어긋난다.

```bash
python -m ner.classifier --lang vi --model-name vinai/phobert-base-v2 \
    --group-key orig --seed 42 --train-seed 42 --precision fp16 \
    --output-dir results/classifier/vi/<run>
python src/ner/scripts/build_ner_prod.py --run-dir results/classifier/vi/<run> --lang vi
```

| 아티팩트 | 위치 | 역할 |
|---|---|---|
| 배포 추론 | `src/ner/scripts/eval_ja_ner_test.py`(`.sh`=uv 래퍼) | 학습 없이 고정 test + 저장 `thresholds.json`으로 추론·태깅·P/R/F1. 절대경로만. 기본 레이아웃 `/data/gov-rnd/ner/ja/{model,data/test.jsonl,thresholds.json}` |
| 출하 번들 | `data/stockmark/ja_ner_prod_seed1/` | `model/` + `data/{train,valid,test}.jsonl` + `metrics.json` + `thresholds.json` + `MODEL_CARD.md` |
| 출하 스펙 | `docs/reports/japanese-bert-classifier-spec.md` | 모델·데이터·엔티티·평가지표 단일 출처(10-fold pooled 0.9361 / raw 0.9273) |

> 배포 추론은 "책임 경계 제외(추론 서빙)"와 직교 — `scripts/`의 독립 도구로
> classifier 패키지를 import만 한다(패키지에 서빙 코드 없음). 상시 REST
> 서빙은 `src/server/`(본 단계 범위 밖).

### EN 출하 (deploy)

EN 은 **학습과 포장을 두 단계로 나눈다.** 학습은 CLI 가 그대로 맡고, 포장
스크립트는 그 산출물을 배포 레이아웃으로 옮기기만 한다. 학습 경로를 포장
스크립트 안에 복제하면 배포 체크포인트가 CLI 아닌 그 스크립트의 산물이 돼,
백본 벤치마크 원장과 수치를 견주는 일이 서로 다른 코드 경로를 비교하는 것이
된다.

```bash
# 1) 학습 — 3-seed baseline 의 seed42 조건 그대로
python -m ner.classifier --lang en --group-key orig \
    --seed 42 --train-seed 42 --precision bf16 \
    --output-dir results/classifier/en/roberta-3seed/roberta_base_seed42

# 2) 포장 — /data/ner/en 으로
python src/ner/scripts/build_ner_prod.py \
    --run-dir results/classifier/en/roberta-3seed/roberta_base_seed42 --lang en
```

| 아티팩트 | 위치 | 역할 |
|---|---|---|
| 포장 | `src/ner/scripts/build_ner_prod.py` | run 의 `best/` + tokenizer(학습과 같은 `load_tokenizer`) → `model/`, 분할 재유도 → `data/`, `metrics.json` 이식, `MODEL_CARD.md` 생성. 학습은 안 한다. 언어는 run 의 `metrics.json` 에서 읽고 `--lang` 은 대조용이다 |
| 출하 번들 | `/data/ner/en/` | `model/` + `data/{train,valid,test}.jsonl` + `metrics.json` + `MODEL_CARD.md`. `thresholds.json` 없음(VI 와 같이 임계값 미적용) |
| 배포 metric | `/data/ner/en/metrics.json` | 출하한 run 의 metric 과 포장 정보 |
| 검사 | `tests/ner/classifier/test_en_deploy_package.py` | 분할 고정값·데이터 지문 · test 그룹 누출 0 · 붕괴 검출 바닥(strict micro-F1 ≥ 0.85) · 오프라인 자립 로드 |

**포장 스크립트가 분할을 다시 유도하는 이유** — 학습 CLI 는 분할 JSONL 을
저장하지 않는다. 같은 인자로 다시 부르면 결정적으로 같은 분할이 나오지만,
그 사실을 믿고 넘어가는 대신 유도한 크기를 run 의 `metrics.json` 기록과
대조해 어긋나면 중단한다. 실제로 학습에 쓰이지 않은 분할을 배포 데이터로
적어 두는 것이 여기서 가능한 가장 조용한 실패이기 때문이다.

**test 홀드아웃이 JA 의 100문장이 아닌 이유** — EN gold 는 EVT 보유 행이
856(1.1%)·PROD 가 1,754(2.3%)라, 100문장을 떼면 두 타입이 각각 한두 행만
들어와 측정이 성립하지 않는다. JA 는 원본이 5,270행이라 그 크기가 불가피하지만
EN 은 76,378행이라 벤치마크와 같은 `test_ratio=0.1`(7,637행)을 그대로 쓴다.
폴더 구조만 동형이고 홀드아웃 크기는 다르다. VI 도 issue-262 재출하에서
`test_ratio=0.1`(3,774행)로 옮겼다 — 옛 101행 홀드아웃은 엔티티 보유·문맥어
3개 이상으로 고른 것인데 그 선별 인자가 지금 CLI 에 없어 재현되지 않는다.

**재현 대조를 하지 않는 이유** — 처음에는 배포런이 같은 시드의 벤치마크 run 을
재현할 것으로 보고 수치 일치를 검사에 넣었으나, 그 전제가 거짓이다. best 에포크
선택이 valid `eval_loss` 기준이라 미세한 수치 차이가 어느 체크포인트를 출하할지를
뒤집고, 예측 span 복원이 라벨 생성과 같은 offset 배열을 쓰므로 채점 경로도 완전히
결정적이지 않다. 현재 검사는 패키지 자체의 분할·누출·품질·자립 조건을 본다.
과거 원장과의 대조는 원장 폐기와 함께 제거했다. 바닥을 좁게 조이면 seed 뽑기를
통과 조건으로 만드는 셈이다.

**포장 스크립트는 언어별 사본을 두지 않는다** — 분할 재유도·지문 대조·누출
가드는 언어와 무관한 안전장치라, 언어마다 복사해 두면 그 장치가 여러 벌이 되고
한쪽만 고쳐지는 순간 조용히 갈린다. 언어에 딸린 것은 출력 경로와 카드 문구뿐이라
run 의 `metrics.json` 이 선언한 `lang` 에서 끌어온다. 카드의 토크나이저 줄도
언어별 표가 아니라 **실제로 동봉된 토크나이저**에서 만든다 — 백본을 바꿨을 때
카드만 옛말이 되는 일을 막기 위해서다. 이 파라미터화가 어느 언어에서도 같게
도는지는 `tests/ner/scripts/test_build_ner_prod.py` 가 합성 run 으로 태워 본다.

**EN EMAIL 은 seed 뽑기를 탄다** — 같은 설정 3-seed 에서 EMAIL strict F1 이 크게
갈린다. 원인은 아직 밝혀지지 않았다. 한때 정답표 경계 결함(길이 0 offset 이 엔티티
밖 문장부호를 삼킨다) 탓으로 봤으나, 그 결함을 똑같이 안고 학습한 백본 5종 중 4종은
seed 간 폭이 거의 없고 붕괴는 `roberta_base_seed43` 단일 런이라 귀속이 서지 않는다.
같은 설정을 두 번 돌린 `roberta_base_seed42` 와 `deploy-trainseed42` 사이에도 overall
strict F1 이 벌어져, 재현 격차 자체가 이 하네스의 미해결 문제다. 배포 카드의 §운영
주의에 수치와 함께 적어 둔다. 경계 결함 쪽은 별도로 수정됐다(위 §fast 경로).

### KO 출하 (deploy)

KO 도 EN 과 같은 두 단계다 — 학습은 CLI, 포장은 그 산출물을 옮기기만 한다.
포장 스크립트도 같은 것을 쓴다.

```bash
# 1) 학습 — 원장 k-fold 와 같은 group-key
python -m ner.classifier --lang ko --group-key id \
    --seed 42 --train-seed 44 \
    --output-dir results/classifier/ko/issue262-email-localpart-trainseed44

# 2) 포장 — /data/ner/ko 로
python src/ner/scripts/build_ner_prod.py \
    --run-dir results/classifier/ko/issue262-email-localpart-trainseed44 --lang ko
```

**`--train-seed` 를 valid 로 고르는 이유** — 같은 데이터·같은 데이터 시드에서도
head 초기화 시드에 따라 EMAIL 이 흔들린다. issue-262 재출하 때 42·43·44 중 42 만
valid EMAIL F1 이 0.9566 으로 떨어져 44 를 출하했다. test 로 고르면 그 test 로 내는
판정이 자기 참조가 되므로 기준은 valid 다.

| 아티팩트 | 위치 | 역할 |
|---|---|---|
| 출하 번들 | `/data/ner/ko/` | `model/` + `data/{train,valid,test}.jsonl` + `metrics.json` + `MODEL_CARD.md`. `thresholds.json` 없음(VI·EN 과 같이 임계값 미적용) |
| 배포 metric | `/data/ner/ko/metrics.json` | 출하한 run의 metric과 포장 정보 |
| 검사 | `tests/ner/classifier/test_ko_deploy_package.py` | 출처 선언 · 분할 고정값 · 붕괴 검출 바닥(strict micro-F1 ≥ 0.85) · 오프라인 자립 로드 |

**배포 metric과 비교 범위** — 패키지의 `metrics.json`은 기존 run의 metric에
`deploy_package` 포장 정보를 덧붙인다. 현재 검사는 출처 선언과 분할·누출·품질·
자립 조건을 확인한다. 원장 사본과의 verbatim 대조는 원장 폐기와 함께 제거했다.
교차검증 추정치와 단일 홀드아웃 수치는 평가 기준이 다르므로 직접 비교하지 않는다.
과거 원장 근거는 [삭제 전 Git 기록](https://github.com/groovallstar/ner-pipeline/tree/a60cb813d0be19a1ccb414c660c83c6407bb50a5/certified/classifier)으로 보존된다.


**서빙까지 한 이슈로 닫은 이유** — EN 은 라틴 스크립트에 고유 코드포인트가 없어
양성 감지가 불가능했고, 그래서 `SUPPORTED_LANGS`·`detect.py` 를 손대는 일이 별도
결정으로 미뤄졌다. 한글은 결정적 스크립트 신호라 그 장애물이 없다(`src/server/`).
그 별도 결정은 이후에 열렸다 — 양성 감지 대신 라틴 폴백(다른 신호가 모두 없고
라틴 글자가 있으면 EN)을 택해 서빙을 붙였고, 오분류를 대가로 받아들였다.

---

## 9. 언어별 분기 요약

| 항목 | JA | VI |
|---|---|---|
| 기본 모델 | `tohoku-nlp/bert-base-japanese-v3` | `xlm-roberta-base` |
| 토크나이저 | slow(BertJapanese, MeCab) → `_encode_ja` | fast(XLM-R) → `_encode_vi`; PhoBERT 시 `_encode_phobert` |
| 의존성 | `fugashi`+`unidic-lite` | (XLM-R 없음) / PhoBERT 시 `pyvi` |
| 기본 데이터 | `data/stockmark/origin.jsonl` | `data/wikiann_vi/origin.jsonl` |
| 누출-free | (원문 중복 적음) | `--group-key orig` 필수(WikiANN 원문 중복) |
| 출하 | 번들 + `eval_ja_ner_test.py` | `eval_vi_ner_test`(`/data/gov-rnd/ner/vi`) |

JA·VI 평가 스크립트와 셸 래퍼는 기본적으로
`/data/gov-rnd/ner/{ja,vi}/{model,data/test.jsonl,thresholds.json}`을 읽는다.
다른 위치의 번들은 `--model-dir`, `--test`, `--thresholds`로 지정한다.
포장 스크립트의 기본 출력은 여전히 `/data/ner/{lang}`이므로 새 평가 경로에
포장하려면 `--out-dir /data/gov-rnd/ner/<lang>`을 지정하고, JA의
`thresholds.json`도 해당 언어 디렉터리로 복사한다.

KO는 `monologg/koelectra-base-v3-discriminator`(ELECTRA 계열, `--precision fp16`
기본), `data/klue/origin.jsonl`. 행마다 고유한 `id` 를 group-key 로 쓴다. 출하는
`/data/ner/ko/`(§8)이고 REST 서버가 이 경로를 로드한다.

EN은 `roberta-base`(백본 벤치마크로 확정), `data/ontonotes_en/origin.jsonl`,
fast(RoBERTa BPE) 토크나이저라 별도 런타임 의존이 없다. 원문 파생 행이 있어
`--group-key orig` 가 필수이고, DeBERTa-v3 발산 전례 때문에 `--precision bf16`
을 쓴다. 출하 경로는 `/data/ner/en/`(§8)이다.

---

## 10. CLI·테스트

```bash
# 본 학습
python -m ner.classifier --lang ja
python -m ner.classifier --lang vi --epochs 5 --batch-size 16
python -m ner.classifier --lang ko

# 스모크 (100/25/50, 1 epoch — CI·dev)
python -m ner.classifier --lang ja --smoke

# 모델·데이터 override
python -m ner.classifier --lang vi \
    --model-name vinai/phobert-base \
    --data data/wikiann_vi/origin.jsonl --max-length 256 --lr 5e-5

# 층화 K-fold (누출-free)
for fold in 0 1 2 3 4 5 6 7 8 9; do
  python -m ner.classifier --lang ja \
      --data data/stockmark/origin.jsonl \
      --kfold 10 --fold-index ${fold} --group-key orig \
      --output-dir results/classifier/ja_sweep/<실험>/fold${fold}
done
python -m ner.classifier.kfold_pool \
    --fold-dirs results/classifier/ja_sweep/<실험>/fold{0..9}
```

기본값: `--valid-ratio 0.1 --test-ratio 0.1 --seed 42 --max-length 256
--epochs 5 --batch-size 16 --lr 5e-5`. 콘솔 출력 모드는 `--metric-mode
{strict,relaxed,both}`(기본 both) — `metrics.json`은 항상 양쪽 저장이라
영향은 콘솔 한정.

### 테스트

```bash
python -m pytest tests/ner/classifier/ -q
```

- `test_data_utils.py` — 라벨 맵 / BIO 정렬 / span 디코드 / split 결정성 /
  층화·group K-fold 무결성·BC
- `test_encode.py` — 실제 토크나이저(JA·VI·DeBERTa-V3·PhoBERT) round-trip
- `test_error_analysis.py` — span 오류 분류·집계·검수 샘플링
- `test_kfold_pool.py` — pooled F1 손계산 일치 / cross-fold 누출 검출·카운트
- `test_confidence_threshold.py` — scored decode·apply·fit·save/load
- `test_boundary_weights.py` — `boundary_weights_tensor` B-/I-/O weight 산출

---

이전 단계 ← [3. 검증](3-verification.md) | 개요 ← [README](README.md)
