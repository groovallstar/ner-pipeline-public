# NER REST API 연동 가이드

텍스트를 보내면 인물·장소·조직 등 개체명과 그 위치(원문에서 몇 번째 글자인지)를 돌려줍니다. 일본어(`ja`)·한국어(`ko`)·베트남어(`vi`)·영어(`en`)를 지원합니다.

## 1. 접속 정보


| **항목**       | **값**                                |
| ------------ | ------------------------------------ |
| 프로토콜         | HTTPS, JSON                         |
| Base URL     | 운영 담당자가 전달한 보호된 HTTPS URL |
| Content-Type | `application/json` (요청·응답 공통, UTF-8) |

공유 배포에서는 인증이 필수이므로 전달받은 API 키를 `X-API-Key` 헤더에 넣어 요청합니다.
키가 없거나 일치하지 않으면 HTTP 401을 반환합니다. 실제 키와 텍스트를 공유망의
평문 HTTP 주소로 보내지 마세요. 이 문서는 운영 주소나 TLS 상태를 검증한 결과가
아니며, 접속 URL과 인증서는 운영 담당자에게 확인해야 합니다.

## 2. 엔드포인트


| **메서드·경로**     | **설명**              |
| -------------- | ------------------- |
| `POST /v1/ner` | 텍스트에서 개체명 추출(단일·배치) |


## 3. `POST /v1/ner` — 개체명 추출

### 3.1 요청

본문에 `text`(단일) 또는 `texts`(배치) **둘 중 하나**를 넣습니다. 둘 다 넣거나 둘 다 비우면 400입니다.


| **필드**  | **타입** | **필수** | **설명**                                                        |
| ------- | ------ | ------ | ------------------------------------------------------------- |
| `text`  | string | 택일     | 단일 텍스트                                                        |
| `texts` | string[] | 택일     | 배치 텍스트(여러 문장을 한 번에)                                           |
| `lang`  | string | 선택     | `ja`·`ko`·`vi`·`en` 중 하나입니다. **생략하면 자동 감지**하며, 그 외 값은 400입니다. |


### 3.2 응답 — 단일(`text` 요청)

`200 OK`. `lang`은 지정했거나 자동 감지된 언어를 리턴합니다.

```json
{
  "lang": "ja",
  "entities": [
    {"label": "PER", "start_char": 0, "end_char": 4, "text": "織田信長"},
    {"label": "LOC", "start_char": 5, "end_char": 12, "text": "東京都千代田区"}
  ]
}
```

### 3.3 응답 — 배치(`texts` 요청)

`200 OK`. `results`는 **입력 순서와 1:1**이며, 각 항목은 단일 응답과 같은 `{lang, entities}` 구조입니다.

```json
{
  "results": [
    {"lang": "ja", "entities": [{"label": "ORG", "start_char": 0, "end_char": 3, "text": "トヨタ"}]},
    {"lang": "vi", "entities": [{"label": "LOC", "start_char": 0, "end_char": 6, "text": "Hà Nội"}]}
  ]
}
```

### 3.4 결과 항목 필드

응답의 `entities`(배치는 각 `results[i].entities`)에 담기는 항목 하나는 원문에서 찾아낸 개체명(인물·장소·조직 등) 하나이며, 아래 필드로 이루어집니다.


| **필드**       | **타입** | **설명**                  |
| ------------ | ------ | ----------------------- |
| `label`      | string | 개체명 종류(§4의 10종 중 하나)    |
| `start_char` | int    | 개체가 시작하는 글자 위치(0부터, 포함) |
| `end_char`   | int    | 개체가 끝나는 글자 위치(제외)       |
| `text`       | string | 그 위치에 해당하는 원문 글자        |


서버는 입력을 **NFC로 정규화**한 뒤 추론합니다. NFC 정규화된 입력을 `start_char`부터 `end_char` 앞까지 자르면 응답의 `text`가 됩니다. 분해형(NFD) 입력은 정규화 전 원문과 위치가 다를 수 있습니다. 예를 들어 NFC 입력 `織田信長は東京都千代田区に住んでいた。`에서 `東京都千代田区`의 위치는 `start_char` 5, `end_char` 12입니다.

> **글자(코드포인트) 단위**: 위치는 바이트·UTF-16이 아니라 유니코드 글자 기준입니다. UTF-16을 쓰는 언어(자바스크립트·자바)에서 이 값으로 직접 자르면 이모지 등 일부 문자에서 어긋날 수 있으니, 응답의 `text`를 그대로 쓰는 것을 권합니다.

### 3.5 언어 처리 규칙

`lang`을 명시했는지에 따라 미지원 입력의 처리가 다릅니다.


| **상황**                               | **결과**                                                      |
| ------------------------------------ | ----------------------------------------------------------- |
| `lang`을 `ja`·`ko`·`vi`·`en`으로 명시합니다. | 그 언어 모델로 추출                                                 |
| `lang`을 그 외 값으로 명시                   | **400** (`unsupported lang '...'`)                          |
| `lang`을 생략하고 지원 언어로 감지됩니다.           | 감지된 언어로 추출, 응답에 리턴                                          |
| `lang`을 생략하고 언어 고유 신호도 라틴 문자도 없습니다.  | **200** + `{"lang": "unsupported", "entities": []}` (에러 아님) |


자동 감지 결과가 `unsupported`이면 모델을 호출하지 않고 **200과 빈 결과**를 반환합니다. 한자만 있는 텍스트가 여기에 해당합니다.

**자동 감지 순서**: 가나가 있으면 `ja`, 한글 음절·자모가 있으면 `ko`, 베트남어 변별 부호(horn·hook-above·dot-below) 또는 `đ`가 있으면 `vi`로 판별합니다. 여러 신호가 섞이면 이 순서대로 먼저 맞는 언어를 선택합니다. 이 신호들이 없지만 라틴 문자가 있으면 `en`으로 폴백하고, 라틴 문자도 없으면 `unsupported`를 반환합니다.

무부호 베트남어(không dấu)와 로마자로 적은 일본어도 `en`으로 분류되므로, 이런 입력은 `lang`을 직접 지정해야 합니다. 영어 폴백은 영어임을 판별한 결과가 아닙니다.

## 4. 개체명 종류(label)

`label`은 아래 10종 중 하나입니다. 상세 기준은 [canonical 엔티티 스키마](data/canonical-entity-schema.md)를 따릅니다.

한국어의 `ORG`는 정부·행정·공공·정치 기관 등으로 범위가 좁으며, 민간 기업·학교·인공 시설은 추출 대상에서 제외합니다. 아래 조직·시설 설명과 예시는 일본어·베트남어·영어의 기준입니다.


| **라벨**        | **설명**                                       | **예시**                                                |
| ------------- | -------------------------------------------- | ----------------------------------------------------- |
| `PER`         | 인물: 사람 이름(풀네임·성·이름·별명). 직함·호칭은 제외            | `織田信長` / `Hồ Chí Minh`                                |
| `LOC`         | 지명·주소: 국가·행정구역·자연지명(산·강·바다)·주소.              | `東京`·`富士山` / `Hà Nội`·`Vịnh Hạ Long`                  |
| `ORG`         | 조직·시설: 기업·정부·학교·역·공항·병원·종교시설 등 조직과 모든 인공 시설  | `トヨタ自動車`·`東京駅` / `Vietnam Airlines`·`Sân bay Nội Bài` |
| `PROD`        | 제품·작품: 시판 물품·창작물(영화·음악·서적·게임)·소프트웨어·모델명 제조물  | `iPhone`·`NHKスペシャル` / `Galaxy S24`·`Doraemon`         |
| `EVT`         | 행사·사건: 1회성 행사·전쟁·조약·대회·재해·선거                 | `関ヶ原の戦い`·`東日本大震災` / `Chiến tranh Việt Nam`            |
| `DAT`         | 날짜: 연·월·일·기간·상대날짜·시대·요일 | `1985年4月3日`·`昨日` / `năm 1985`                         |
| `EMAIL`       | 이메일 주소: `local@domain.TLD` 완전 형식(TLD 포함)     | `taro@example.com`                                    |
| `PHONE`       | 전화번호: 국내·국제(하이픈·공백·국가번호 허용)                  | `090-1234-5678` / `+84 90 1234567`                    |
| `ID_NUM`      | 개인 식별 번호: 마이넘버·CCCD·주민등록번호·사원번호 등 숫자열        | `284257239645`                                        |
| `CREDIT_CARD` | 신용카드 번호: 13~19자리(공백·하이픈 구분자 허용)               | `4065 0551 3022 4539`                                 |


## 5. 에러 규격

모든 에러는 아래의 공통 JSON 형식으로 반환됩니다.

```json
{"error": {"status": 400, "message": "provide exactly one of 'text' or 'texts'"}}
```


| **상태**  | **발생 조건**                               | **대응**                      |
| ------- | --------------------------------------- | --------------------------- |
| **400** | `text`·`texts` 택일 위반, 또는 지원 외 `lang` 명시 | 요청 형식 수정                    |
| **401** | API 키 누락·빈 값·불일치 | 키 주입과 권한 확인 후 재요청 |
| **404** | 존재하지 않는 경로로 요청                          | 엔드포인트 경로 확인                 |
| **405** | 경로는 맞으나 메서드 불일치                         | `Allow` 헤더의 메서드 재요청         |
| **413** | 요청 바디·텍스트·배치 크기 한도를 초과했습니다.             | 입력을 나눠 재전송                  |
| **422** | JSON 스키마 위반(타입 오류 등)                    | 본문 타입 확인                    |
| **429** | 대기 가능한 요청 수 또는 대기 시간 한도 초과       | 잠시 기다린 뒤 다시 요청     |
| **500** | 서버 내부 오류                                | 서버 담당자에게 오류 발생 사실 전달        |
| **503** | 요청 언어 모델 미준비                            | 잠시 기다린 뒤 다시 요청               |


- **503**이 발생하면 잠시 기다린 뒤 다시 요청하고, 계속 실패하면 서버 담당자에게 알립니다. 서버 측에서는 해당 언어 모델의 준비 상태를 확인합니다.
- **500**이 발생하면 서버 담당자에게 오류 발생 사실을 전달합니다. 서버 측에서는 로그를 확인하여 원인을 점검합니다.
- **400·413·422는 요청 자체의 문제**이므로 그대로 재시도하지 말고 요청을 고쳐야 합니다.

### 동시 요청 처리 한도

현재 설정은 다음과 같습니다. 단건과 배치는 HTTP 요청 하나당 추론 슬롯 하나를 사용합니다.

- 최대 8건이 동시에 추론합니다.
- 추가 요청은 최대 32건까지 대기하며, 추론 슬롯이 비면 들어갑니다.
- 대기 큐가 가득 차거나 10초 안에 추론을 시작하지 못하면 429를 반환합니다.

429 오류가 발생하면 1초 동안 기다린 뒤 다시 요청합니다. 오류가 반복되면 동시에 보내는 요청 수를 줄입니다. 무한히 재요청하지 않도록 최대 시도 횟수나 전체 대기 시간을 정하고, 그 한도를 넘으면 재시도를 중단합니다.

## 6. 요청 크기 한도


| **한도**             | **현재 설정값**           | **초과 시** |
| ------------------ | -------------------- | -------- |
| 요청 바디 크기           | 2 MiB (2,097,152바이트) | 413      |
| 텍스트 1건 길이          | 20,000자              | 413      |
| 배치 텍스트 개수(`texts`) | 64개                  | 413      |
| 배치 전체 글자 합         | 100,000자             | 413      |


## 7. 호출 및 응답 예시 (curl)

아래 `# →`는 응답 구조를 설명하는 예시이며, 현재 배포에서 재측정한 결과가 아닙니다. 실제 개체 추출 결과는 모델과 임계값에 따라 달라질 수 있습니다. `NER_API_URL`에는 전달받은 HTTPS URL을, `NER_AUTH_HEADERS`에는 비밀 관리 도구로
준비한 헤더 파일 경로를 지정합니다. 헤더 파일은 `X-API-Key` 값을 포함하며
소유자만 읽을 수 있게 하고 소스·로그에 기록하지 않습니다. 키 값을 curl 인자에
직접 넣지 않도록 파일에서 읽습니다. 앞의 단일·배치 JSON 응답도 구조 예시입니다.

### 7.1 정상 응답

```bash
# 단일 — 언어 자동 감지(일본어)
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' \
  -d '{"text":"織田信長は東京都千代田区に住んでいた。"}'
# → {"lang":"ja","entities":[
#      {"label":"PER","start_char":0,"end_char":4,"text":"織田信長"},
#      {"label":"LOC","start_char":5,"end_char":12,"text":"東京都千代田区"}]}

# 배치 — 혼합 언어(텍스트별 감지)
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' \
  -d '{"texts":["トヨタは日本の会社です。","Hà Nội là thủ đô."]}'
# → {"results":[
#      {"lang":"ja","entities":[
#        {"label":"ORG","start_char":0,"end_char":3,"text":"トヨタ"},
#        {"label":"LOC","start_char":4,"end_char":6,"text":"日本"}]},
#      {"lang":"vi","entities":[
#        {"label":"LOC","start_char":0,"end_char":6,"text":"Hà Nội"}]}]}

# 언어 명시(자동 감지 대신 직접 지정)
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' \
  -d '{"text":"アップルは2007年にiPhoneを発売した。","lang":"ja"}'
# → {"lang":"ja","entities":[
#      {"label":"ORG","start_char":0,"end_char":4,"text":"アップル"},
#      {"label":"PROD","start_char":11,"end_char":17,"text":"iPhone"}]}
```

### 7.2 오류 응답

```bash
# 401 — 인증 헤더 누락
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H 'Content-Type: application/json' -d '{"text":"hello","lang":"en"}'
# → {"error":{"status":401,"message":"invalid or missing API key"}}

# 401 — 아래 값은 실제 키가 아닌 오류 확인용 합성 값입니다.
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H 'X-API-Key: invalid-example-key' \
  -H 'Content-Type: application/json' -d '{"text":"hello","lang":"en"}'
# → {"error":{"status":401,"message":"invalid or missing API key"}}

# 400 — text·texts 를 둘 다 안 보냄(택일 위반)
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' -d '{}'
# → {"error":{"status":400,"message":"provide exactly one of 'text' or 'texts'"}}

# 400 — 지원하지 않는 lang 명시
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' -d '{"text":"a","lang":"th"}'
# → {"error":{"status":400,"message":"unsupported lang 'th'"}}

# 413 — 아래 자리표시자를 실제 20,001자 이상 문자열로 바꿔야 발생합니다.
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' -d '{"text":"<20,001자 이상 텍스트>"}'
# → {"error":{"status":413,"message":"text exceeds max_chars (20000)"}}

# 422 — 타입 오류(texts 가 리스트가 아님)
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' -d '{"texts":5}'
# → {"error":{"status":422,"message":"request validation failed (1 error(s))"}}

# 429 — 대기 큐가 가득 찼을 때(부하 상황에 따라 발생)
# → Retry-After: 1
# → {"error":{"status":429,"message":"queue full (>= 32 waiting)"}}
# 429 — 제한 시간 안에 추론을 시작하지 못했을 때
# → Retry-After: 1
# → {"error":{"status":429,"message":"acquire timed out (10.0s)"}}

# 503 — 요청 언어 모델이 아직 로드되지 않음
curl --proto '=https' -sS -X POST "${NER_API_URL:?Set NER_API_URL}/v1/ner" \
  -H "@${NER_AUTH_HEADERS:?Set NER_AUTH_HEADERS}" \
  -H 'Content-Type: application/json' -d '{"text":"東京","lang":"ja"}'
# → {"error":{"status":503,"message":"model for lang 'ja' is not loaded"}}
```

### 7.3 키 없는 로컬 개발

무인증 예제는 `NER_SERVER_API_KEY`를 설정하지 않은 호스트 loopback 실행에만
해당합니다. 키가 필수인 Docker 배포나 공유 proxy에 이 예제를 적용하지 않습니다.

```bash
curl -sS http://127.0.0.1:8008/v1/ner \
  -H 'Content-Type: application/json' -d '{"text":"hello","lang":"en"}'
```
