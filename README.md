# 입시 상담 RAG 서버 (admission-rag-chain)

대학 입시 질문에 **쌓아 둔 상담 자료를 찾아 근거로 답하는 한국어 RAG(Retrieval-Augmented Generation, 검색 증강 생성) 서버**다.
질문은 하이브리드 검색 → 재순위화 → LLM 생성 순서로 처리된다. 검색은 nDCG **0.848**, 답변은 LLM 채점 1,369문항 평균 **4.39 / 5점**을 기록했다 (둘 다 색인에 있는 질문으로 잰 값이다. 5장 참고).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async%20streaming-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.x-1C3C3C)
![Elasticsearch](https://img.shields.io/badge/Elasticsearch-BM25%20%2B%20kNN-005571?logo=elasticsearch&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker%20%2F%20AWS-2496ED?logo=docker&logoColor=white)

## 1. 프로젝트 개요

이 저장소는 대학 입시 상담 챗봇의 **RAG 서버**다. 질문이 들어오면 하이브리드 검색과 재순위화로 근거를 모으고, 그 근거로 만든 답변을 스트리밍으로 보낸다.

- **지금 답변의 근거**: 전문가가 정리한 재외국민 특례 입시 질문 · 답변 (구글 시트 → `kgs_index`)
- **준비한 확장 자료**: 국내 대학 모집요강 PDF. 파싱 · 청킹 코드는 있지만 서버의 검색 대상에는 아직 연결하지 않았다 (7장)

대화 문맥도 함께 관리한다. 세션별 대화 기록은 PostgreSQL에 쌓이며, 8건을 넘으면 LLM이 이전 대화를 요약본(사용자 프로필, 200토큰 이내)으로 압축한다. 이후 질문부터는 이 요약본과 최근 8건의 대화가 프롬프트에 함께 제공되어, 오래된 대화의 맥락을 잃지 않으면서 토큰 사용량을 일정하게 유지한다.

**핵심 성과**

- **검색 품질**: BM25(단어 일치 점수)와 벡터(의미 유사도)의 가중치를 바꿔 가며 최적점을 찾아 nDCG **0.848**을 얻었다. BM25만 쓸 때(0.818)보다 3.6%, 벡터만 쓸 때(0.761)보다 11.4% 높다
- **답변 품질**: MT-Bench 방식 LLM 평가 1,369문항에서 평균 **4.39 / 5점**, 만점 비율 69%
- **산출물**: 스트리밍 API 서버, 시트 · PDF 적재 코드, Docker · ECR · EC2 배포 정의까지 만들었다

검색 · 답변 평가는 2025-11-28 ~ 2025-12-01 무렵에 했고(결과 파일 이름 기준), 저장소는 2026-07에 정리해 올렸다.

<br>

## 2. 시스템 아키텍처 및 파이프라인

답은 먼저 쌓아 둔 지식에서 나오고, 질문이 오면 그 지식을 찾아 답한다. 지식을 쌓는 **배치 작업**과 질문을 처리하는 **실시간 작업**이 따로 돈다.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
    S["구글 시트<br/>전문가 질문 · 답변"]
    P["Google Drive<br/>모집요강 PDF"]
    PP["PDF 파싱 · 청킹"]
    I["형태소 분석 · 임베딩"]
    ES[("Elasticsearch<br/>kgs_index")]
    PX[("PDF 전용 색인")]
    Q["사용자 질문"]
    R["질의 재구성<br/>대학명 필터"]
    H["하이브리드 검색<br/>BM25 + 벡터"]
    K["재순위화<br/>Cohere, 최대 5건"]
    G["답변 생성 · 스트리밍<br/>gpt-4o-mini"]
    DB[("PostgreSQL<br/>대화 기록 · 요약")]
    S --> I --> ES
    P --> PP --> PX
    PX -. "서버 검색에는 미연결" .-> H
    Q --> R --> H --> K --> G
    ES -- "근거 문서" --> H
    DB -. "요약본 + 최근 8건" .-> G
    G -. "기록 저장" .-> DB
```

| 구성 요소 | 파일 | 역할 |
|---|---|---|
| API 서버 | `es_server.py` | `/chat`, `/chat-stream`, 대화 기록 · 요약 저장 |
| RAG 체인 | `rag_model.py` | 검색 → 재순위화 → 프롬프트 → LLM 연결 |
| 질의 처리 | `utils/rag_filter_query.py` | 질문에서 대학명과 검색 문장 분리, 별칭을 표준명으로 변환 |
| 검색기 | `utils/rag_retriever.py` | BM25 · 벡터 검색, Cohere 재순위화 |
| 대화 요약 | `utils/rag_summary.py` | 요약 생성 · 갱신 시점 판단 |
| 시트 적재 | `utils/rag_prep_sheet.py`, `utils/rag_prep_upload.py` | 시트와 색인을 비교해 추가 · 삭제분만 반영 |
| PDF 적재 | `utils/rag_pdf_parser.py`, `utils/rag_pdf_pipeline.py` | 3종 파서 실행, 섹션 인식 청킹 |

<br>

### 2.1 데이터 적재 파이프라인 (배치)

**질문 · 답변 시트 → `kgs_index` (서버가 검색하는 색인)**

1. 수집: 시트에서 `정확` 또는 `최종`으로 판정됐거나 전문가 답변이 있는 행만 고른다.
2. 비교: 행 내용으로 만든 해시를 문서 ID로 써서, 새로 생긴 행은 추가하고 없어진 행은 지운다.
3. 형태소: Kiwi로 질문과 답변을 형태소 단위로 나눠 `question_morph`, `text_morph` 필드를 만든다.
4. 색인: JSONL로 S3에 저장한 뒤 임베딩해 `bulk`로 올린다. 본문 · 형태소 · 벡터 · 메타데이터가 한 문서에 함께 들어간다.

**모집요강 PDF → PDF 전용 색인 (검색 미연결)**

1. 수집: `GoogleDriveManager`가 `모집요강 > 2026 > 수시` 폴더 계층을 순회하며 PDF를 내려받는다.
2. 파싱: 하나의 PDF를 3종 파서(Upstage, LlamaParse, PyMuPDF4LLM)로 파싱한다. 파서별 결과는 비교 · 앙상블을 위해 S3 `pdf_parsed/` 아래에 각각 보관한다.
3. 청킹: 로마숫자, `제N장`, `가.`, `(1)` 등의 패턴으로 대 · 소제목 계층을 복원한다. 표(`<table>`)는 통째로 분리하고, 제목만 있는 청크는 다음 본문과 병합한다.
4. 색인: 파서마다 색인을 따로 만드는 함수까지 작성했다. 실행 명령에서는 주석으로 막혀 있다 (7장).

<details>
<summary><b>PDF 청크 메타데이터 필드</b> (펼쳐보기)</summary>

| 필드 | 의미 |
| --- | --- |
| `university` | 대학명 |
| `year` | 모집 연도 |
| `admission_type` | 수시 / 정시 |
| `document_type` | 문서 종류 |
| `section_main` / `section_sub` | 문서 섹션 계층 (대제목 / 소제목) |
| `type` | text / table / image |
| `page_number` | 페이지 번호 |
| `parser` | 청크를 생성한 파서 |

</details>

<br>

### 2.2 질의응답 파이프라인 (실시간)

사용자 질문 1건이 답변으로 이어지는 온라인 처리 흐름이다. 산출물은 두 개의 API(`/chat` 단건 JSON, `/chat-stream` NDJSON 스트리밍)와 PostgreSQL에 축적되는 대화 기록 · 요약이다.

1. 세션 기록 로드: PostgreSQL에서 대화 기록과 요약을 불러온다. 서버 기동 시 세션 캐시를 미리 채운다.
2. 질의 재구성: LLM이 질문에서 대학명 목록과 핵심 검색 문장(`rewritten_query`)을 분리한다.
3. 대학명 필터 생성: 추출한 대학명을 `config/university.json`으로 표준명으로 바꿔 메타데이터 필터(`+ 공통`)를 만든다.
4. 하이브리드 검색: 대학마다 한 번, `공통`으로 한 번씩 찾은 BM25와 벡터 결과를 `EnsembleRetriever`로 결합한다.
5. 재순위화: Cohere가 관련도를 다시 매겨 0.7 이상인 문서를 최대 5건 남긴다.
6. 답변 생성: 검색 근거에 대화 요약본과 최근 8건 대화를 더해 프롬프트를 구성하고, 한국어 답변을 스트리밍한다.
7. 저장: 질문 · 답변을 PostgreSQL에 기록하고, 대화가 8건을 넘으면 요약본을 백그라운드로 생성 · 갱신한다.

<br>

### 2.3 배포 파이프라인 (CI/CD)

`main` 브랜치에 push하면 이미지 빌드부터 EC2 재배포까지 자동으로 이어지도록 만들었다.

1. GitHub Actions가 `dockerfile/es_rag_dock`으로 이미지를 빌드해 AWS ECR에 올린다.
2. EC2에서 `rag-es-container` 컨테이너가 `8001:8000` 포트 매핑으로 교체 기동된다.

> [!WARNING]
> 현재 이 워크플로는 자동 실행되지 않도록 **비활성화**되어 있다.
> 파일이 `.github/workflows/es_rag.yaml.disabled`로 보관되어 GitHub Actions가 인식하지 않는다.

<br>

### 2.4 폴더 구조

```
admission-rag-chain/
├── es_server.py                   # FastAPI 서버 (메인, Elasticsearch)
├── rag_model.py                   # RAG 체인: 하이브리드 검색 + 재순위화 + 답변
├── app.py                         # Streamlit 테스트 채팅 UI
├── requirements.txt               # 의존성
├── config/
│   ├── config.yaml                # 모델 · 검색 · 인덱스 파라미터
│   └── university.json            # 대학 별칭 → 표준명 사전
├── dockerfile/
│   └── es_rag_dock                # 배포용 Docker 이미지 정의
├── utils/                         # 적재 · 검색 · RDS · S3 유틸리티
│   ├── rag_filter_query.py        # 질의 재구성 + 대학명 정규화
│   ├── rag_retriever.py           # BM25 / 벡터 / 재순위화
│   ├── rag_summary.py             # 대화 요약
│   ├── rag_prep_sheet.py          # 구글 시트 → 문서
│   ├── rag_prep_upload.py         # 시트 · PDF 색인 실행 파일
│   ├── rag_pdf_parser.py          # PDF 파서 3종
│   ├── rag_pdf_pipeline.py        # PDF → S3 → 섹션 인식 청킹
│   └── ...                        # RDS(대화 기록), S3 입출력 등
├── eval/                          # 평가 결과
│   ├── db_test/                   # 검색 엔진 · 파라미터 · 앙상블 실험 (CSV · 그래프)
│   ├── mtbench/                   # MT-Bench 방식 답변 품질 평가
│   ├── retrieval_metrics.csv      # 질의 100개로 한 초기 검색 비교
│   └── locustfile.py              # 부하 테스트
├── notebooks/                     # 실험 노트북 (OCR, Elasticsearch, RDS, 검색 평가)
├── my_rag_project/                # OpenSearch · Weaviate 변형, 이전 버전 실험 코드
└── .github/workflows/             # CI/CD (현재 비활성화)
```

<br>

## 3. 기술 스택

**AI & Data**

| 영역 | 기술 |
| --- | --- |
| RAG 프레임워크 | LangChain 0.3.27 (`RunnableWithMessageHistory`, `EnsembleRetriever`, `ContextualCompressionRetriever`) |
| 답변 LLM | OpenAI `gpt-4o-mini` |
| 질의 재구성 LLM | OpenAI `gpt-4.1-mini` |
| 요약 LLM | OpenAI `gpt-4.1-nano` |
| 임베딩 | OpenAI `text-embedding-3-small` (1536차원) |
| 재순위화 | Cohere `rerank-multilingual-v3.0` |
| 검색 엔진 | Elasticsearch 8.x (BM25 + kNN 하이브리드) |
| 한국어 형태소 | kiwipiepy (Kiwi) |
| PDF 파싱 | Upstage, LlamaParse, PyMuPDF4LLM (글자가 50자 미만인 쪽은 `gpt-4.1-mini`로 OCR) |

**App & Infra**

| 영역 | 기술 |
| --- | --- |
| API 서버 | Python 3.11, FastAPI 0.115.0, Uvicorn 0.30.6 (async 스트리밍) |
| 운영 DB | PostgreSQL (SQLAlchemy Async 2.0.34, asyncpg) |
| 스토리지 | AWS S3 |
| 배포 | Docker, AWS ECR, EC2, GitHub Actions |
| 모니터링 | LangSmith |
| 형상 관리 | `.env`, 서비스 계정 키, 평가 질의셋(`db_paraphrase/`)은 추적하지 않는다 |

OpenSearch · Weaviate 기반 변형 실험은 `my_rag_project/`에 있다.

<br>

## 4. 데이터 전처리 및 모델링

### 4.1 데이터 소스

| 구분 | 내용 | 서버에서 쓰는가 |
| --- | --- | --- |
| 질문 · 답변 시트 | 재외국민 특례 중심의 입시 질문과 답변. 2025-12 검색 평가 당시 색인 1,302건 | 쓴다 (`kgs_index`) |
| 대학 별칭 사전 | `config/university.json`. 42개 이름과 별칭 (예: `고려대학교`, `고대` → `고려대`) | 쓴다 (필터) |
| 대화 기록 | PostgreSQL `qna_chat_history` · `qna_summary` | 쓴다 (문맥) |
| 모집요강 PDF | 국내 대학 모집요강 (Google Drive, `모집요강 > 2026 > 수시`). 문서 수 기록 없음 | 아직 안 쓴다 |
| 평가 데이터 | 검색 평가 질의 1,000개, 답변 평가 1,369문항 | 평가용 |

<br>

### 4.2 전처리

| 처리 | 내용 |
|---|---|
| 답변 고르기 | 판정이 `최종`이면 전문가 답변만, `정확`이면 GPT 답변을, 나머지는 전문가 답변을 쓰고 첨언이 있으면 붙인다 |
| 형태소 분리 | 질문과 답변을 Kiwi로 나눠 빈칸으로 이은 필드를 따로 둔다 |
| 메타데이터 | 연도, 대학, 분류 3단계, 원래 질문을 붙인다. 대학에 매이지 않는 답은 `공통`이다 |
| 임베딩 | 답변 본문만 벡터로 만든다. 질문은 벡터에 들어가지 않는다 |

색인에 실제로 들어 있던 문서 1건이다 (`notebooks/test_elasticsearch.ipynb`).

```
[본문]   ✅ 재외국민특례(3년·12년): 한국 국적 학생이 해외에서 일정 기간 이상 교육을 받은 경우. ...
         -> 벡터로 바꿔 의미 검색에 쓰고, 답변의 근거로 LLM에 넘긴다

[메타]   university: 공통 | year: 2026 | category1: 전형이해 | category2: 3년, 12년특례
         question: 3년, 12년특례와 외국인전형은 어떤 차이가 있나요?
         -> university 로 거르고, question 은 BM25 검색 필드로 쓴다

[형태소] question_morph: 3 년 , 12 년 특례 와 외국인 ...
         -> "특례와"를 "특례"로 찾을 수 있게 조사를 떼어 낸다
```

<br>

### 4.3 모델 작동 근거

| 장치 | 동작 | 이유 |
|---|---|---|
| 질의 재구성 | 질문을 대학명 목록과 검색 문장으로 나눈다. 최근 8건 대화도 본다 | 대학명을 생략하고 앞 대화에 기댄 질문도 검색할 수 있게 한다 |
| 대학명 필터 | 해당 대학과 `공통` 문서만 찾는다 | 다른 대학의 자료가 근거로 섞이는 것을 막는다 |
| 하이브리드 검색 | BM25와 벡터 검색에서 30건씩 뽑아 순위를 합친다 | 둘을 섞은 쪽이 한쪽만 쓸 때보다 점수가 높았다 (5.2) |
| 질문 필드 검색 | 답변 본문과 함께 저장된 질문도 BM25로 찾는다 | nDCG가 크게 오른다 (5.3) |
| 재순위화 기준 | 관련도 0.7 이상, 최대 5건 | 값의 근거는 기록이 없다 |
| 대화 요약 | 8건을 넘으면 처음 만들고, 이후 4건마다 또는 최근 8건이 2,000토큰을 넘으면 갱신한다 | 초기 대화에서는 요약을 만들지 않고, 긴 대화는 바로 줄인다 |
| 요약 · 저장 분리 | 답변을 보낸 뒤 요약을 백그라운드로 돌린다 | 요약 시간이 답변 시간에 더해지지 않는다 |

<br>

### 4.4 하이퍼파라미터와 검증

색인 1,302건에서 질문 1,000개를 뽑아 `gpt-4o-mini`로 바꿔 쓰고, **바꿔 쓴 질문으로 원래 문서를 찾는지**를 쟀다. 검색 대상은 전체 색인이 아니라 뽑은 질문의 문서 **1,001건만 담은 시험용 색인**이다. 800개로 값을 고르고 200개는 확인용으로 남겼다.

| 대상 | 시도한 값 | Elasticsearch 결과 | 지금 설정 |
|---|---|---|---|
| BM25 `k1`, `b` | 4 × 3 = 12조합 | 1.0, 1.0이 최고 (nDCG@30 0.816, 확인용 0.821) | 1.0, 1.0 |
| 벡터 색인(HNSW) `m`, `efc`, `efs` | 4 × 4 × 4 = 64조합 | nDCG@30 0.752 ~ 0.754로 거의 같다 | `m` 8, `efc` 32 |
| BM25 : 벡터 가중치 | 11단계 | 0.6 : 0.4가 최고 | **0.4 : 0.6** (7장) |

<br>

## 5. 성능 평가

1. 검색이 맞는 문서를 위로 올리는가 → 5.2, 5.3
2. 답변이 정답과 맞는가 → 5.4
3. 어떤 검색 엔진과 파서가 나은가 → 5.5, 5.6

<br>

### 5.1 지표 정의

| 지표 | 의미 |
|---|---|
| nDCG@k | 정답 문서가 위에 있을수록 높다. 정답이 1건이라 1위면 1, 2위면 1 / log2(3) = 0.631, 12위면 1 / log2(13) = 0.270이다 |
| MRR@k | 정답 순위의 역수 평균. 2위면 0.5 |
| Count@5 | 상위 5건에 든 정답 수의 평균. 정답이 1건이라 "5건 안에 들 확률"과 같다 |
| MT-Bench 방식 점수 | `gpt-4o`가 정답과 비교해 1 ~ 5점으로 매긴 값 |

`@k`의 k는 평가에 넣은 상위 문서 수다. BM25 · HNSW 실험은 30건으로 고정했고, 5.2 ~ 5.5는 검색기가 돌려준 문서 전체를 쓴다.

<br>

### 5.2 검색 성능: 하이브리드 가중치 스윕

바꿔 쓴 질문 800개로 벡터 비중 α를 0 ~ 1로 바꿔 가며 측정한 결과, Elasticsearch에서는 **α=0.4(BM25 0.6 : 벡터 0.4)가 최적**이었다 ([결과 CSV](eval/db_test/ensemble/ensemble_result_20251201_143004.csv)).

| 구성 (Elasticsearch) | nDCG@k | MRR@k | Count@5 |
| --- | --- | --- | --- |
| 순수 BM25 (α=0) | 0.818 | 0.762 | 0.901 |
| 순수 벡터 (α=1) | 0.761 | 0.691 | 0.839 |
| **하이브리드 (α=0.4)** | **0.848** | **0.800** | **0.933** |
| 하이브리드 (α=0.6, 지금 설정의 비율) | 0.835 | 0.785 | 0.919 |

<img src="eval/db_test/ensemble/ensemble_weight_20251201_143004.png" alt="가중치 α별 nDCG/MRR/Count@5 스윕 결과 그래프" width="720">

- α = 0.3 ~ 0.5는 0.846 ~ 0.848로 거의 같다
- 형태소 필드를 켜고, 대학명 필터와 재순위화는 뺀 상태의 값이다. **서버 전체 흐름의 검색 점수는 아니다**
- 가중치를 고른 질문과 점수를 잰 질문이 같다. 확인용 200개로 다시 재지 않았다
- 시험용 색인(1,001건)에서 잰 값이다. 문서가 더 많은 실제 색인(1,302건)에서는 점수가 낮아질 수 있다

<br>

### 5.3 효과 검증: 형태소와 질문 필드

**목적**: BM25에 형태소 분석과 질문 필드가 실제로 도움이 되는지 확인한다 (Elasticsearch, 질문 500개).

| 검색 필드 | 형태소 분석 | nDCG@k | MRR@k | Count@5 |
|---|---|---|---|---|
| 본문 | 안 씀 | 0.359 | 0.280 | 0.390 |
| 본문 | 씀 | 0.556 | 0.467 | 0.658 |
| 본문 + 질문 | 안 씀 (지금 설정) | 0.572 | 0.500 | 0.628 |
| **본문 + 질문** | **씀** | **0.820** | **0.767** | **0.908** |

- 두 장치를 함께 쓰면 nDCG가 둘 다 없을 때의 2배가 넘는다
- 질문 필드의 효과는 실제보다 크게 나왔을 수 있다. 평가 질문이 바로 그 필드의 질문을 바꿔 쓴 것이기 때문이다

<br>

### 5.4 답변 품질: MT-Bench 방식

색인의 질문 1,369개를 서버와 같은 RAG 체인에 넣고, 답변을 색인의 답변과 비교해 LLM이 채점했다 ([결과 CSV](eval/mtbench/rag_evaluation_mtbench_full.csv)). 평균 **4.39 / 5점**, 표준편차 1.08이다.

| 점수 | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|
| 문항 | **945** | 193 | 98 | 86 | 47 |
| 비율 | **69.0%** | 14.1% | 7.2% | 6.3% | 3.4% |

실제 채점 예시다 (질문과 답을 줄여 옮겼다).

| 질문 | 정답 | RAG 답변 | 점수 |
|---|---|---|---|
| 서강대 3년특례 선발인원은 몇 명인가요? | 2026학년도 3월학기 총 31명 | 2026학년도 3월학기 총 31명 | 5 |
| 성균관대 특례 원서접수는 계열로만 지원하나요? | 계열 단위와 학과 단위가 섞여 있다 | 계열로만 지원하는 것이 맞다 | 3 |
| 중앙대 9월학기 12년특례는 모든 전공이 서류 100%인가요? | 네, 면접 없이 서류평가 100% | 아니요, 선발하지 않는 학과가 있다 | 1 |

- **처음 보는 질문에 대한 점수가 아니다**: 질문과 정답이 모두 검색 대상 색인에 들어 있다. 이 점수는 "답이 색인에 있을 때 찾아서 제대로 옮기는가"를 보여 준다
- **대학명이 없는 질문에 약하다**: 질문에 대학명(별칭 포함)이 있는 1,135문항은 평균 4.47, 없는 234문항은 4.00이다 (결과 CSV에서 별칭 사전의 이름이 들어 있는지로 나눠 계산). 대학명이 없으면 `공통` 문서만 찾으므로, 특정 대학 문서에 있는 답을 놓칠 수 있다
- 채점은 `gpt-4o` 하나로만 했고 사람 채점과 비교하지 않았다

<br>

### 5.5 검색 엔진 비교

| 엔진 | BM25만 (α=0) | 벡터만 (α=1) | 최고점 | 최고점의 α |
|---|---|---|---|---|
| OpenSearch | **0.893** | 0.761 | **0.893** | 0.0 |
| Elasticsearch (채택) | 0.818 | 0.761 | 0.848 | 0.4 |
| Weaviate | 0.737 | 0.725 | 0.839 | 0.5 |

- 숫자는 nDCG@k다. 이 실험에서 **점수가 가장 높은 것은 OpenSearch**이고, 섞지 않고 BM25만 쓸 때가 최고다
- 벡터 검색은 OpenSearch와 Elasticsearch가 같다. 차이는 BM25 쪽에서 난다. OpenSearch는 Nori 분석기를, Elasticsearch는 Kiwi로 나눈 글을 빈칸으로 자르는 분석기를 써서 조건이 같지는 않다
- 점수가 더 낮은 Elasticsearch를 메인으로 고른 이유는 저장소에 기록이 없다

BM25 파라미터(`k1`, `b`) 히트맵과 HNSW 파라미터 실험, 질문 필드 가중치 실험은 `eval/db_test/`에 있다.

<br>

### 5.6 PDF 파서 비교

샘플 PDF 23쪽(이미지형 17쪽, 텍스트형 6쪽)에서 각 파서의 결과가 **Upstage 결과와 얼마나 같은지**를 쟀다 ([노트북](<notebooks/OCR Test.ipynb>)). Upstage를 기준으로 삼았으므로 정확도 순위가 아니다.

| 파서 | 이미지형 F1 | 이미지형 순서 유사도 | 텍스트형 F1 | 텍스트형 순서 유사도 |
|---|---|---|---|---|
| PyMuPDF4LLM (+ GPT OCR) | **0.782** | **0.793** | 0.685 | 0.751 |
| LlamaParse | 0.622 | 0.621 | 0.699 | 0.700 |
| PaddleOCR | 0.271 | 0.464 | 0.502 | 0.522 |
| pdfplumber | 0.000 | 0.000 | **0.999** | **0.773** |

pdfplumber는 글자가 들어 있는 PDF에서는 Upstage와 거의 같은 단어를 뽑지만, 이미지로 된 PDF는 읽지 못한다.

<br>

### 5.7 부하 테스트

스트리밍 챗봇의 체감 성능은 전체 응답 시간보다 **첫 토큰이 도착하기까지의 시간**(TTFT)이 좌우한다. 그래서 Locust 시나리오(`eval/locustfile.py`)를 두 지표를 분리 측정하도록 설계했다. **측정 결과 파일은 저장소에 없어 값은 미측정으로 둔다.**

| 측정 항목 | 방법 |
| --- | --- |
| TTFT (`stream`) | 요청 후 첫 토큰 수신까지의 지연. `chunk_size=1`로 첫 바이트를 즉시 감지 |
| E2E (`non_stream`) | 답변 스트리밍이 끝날 때까지의 전체 시간과 누적 응답 바이트 |

- 가상 사용자가 0.2 ~ 0.5초 간격으로 `/chat-stream`에 같은 입시 질문 1개를 반복 전송한다.
- 응답의 `Content-Type`에 따라 SSE(`text/event-stream`)와 일반 청크 스트림을 자동 분기해 동일한 지표로 기록한다.
- 오류 발생 시점(첫 토큰 전/후)을 구분해서, 첫 토큰 실패와 중간 끊김이 각각 어느 지표에 잡히는지 명확히 했다.

<br>

## 6. 설치 및 실행 방법

**준비**: Python 3.11, Elasticsearch 8.x, pgvector 확장을 쓸 수 있는 PostgreSQL, OpenAI · Cohere API 키, Google 서비스 계정. 저장소 맨 위에 `.env`를 만든다.

| 변수 | 쓰는 곳 |
|---|---|
| `OPENAI_API_KEY`, `COHERE_API_KEY` | 답변 · 임베딩 · 재순위화 |
| `ES_ENDPOINT`, `ELASTIC_API_KEY` | Elasticsearch |
| `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD` | PostgreSQL |
| `GCP_API_KEY` | 서비스 계정 JSON 문자열. 적재 모듈을 함께 불러오므로 **서버만 켤 때도 필요하다** |
| `UPSTAGE_API_KEY`, `LLAMA_CLOUD_API_KEY`, AWS 자격 증명 | 적재 (PDF 파싱, S3) |

```bash
# 1. 설치
git clone https://github.com/ev1025/admission-rag-chain.git
cd admission-rag-chain
pip install -r requirements.txt
pip install streamlit locust beautifulsoup4   # requirements.txt 에 없는 것

# 2. 색인 만들기 (1회, 이후 시트가 바뀔 때). 지금 코드는 Windows 에서만 동작한다
python -m utils.rag_prep_upload

# 3. API 서버 (포트 8000)
python es_server.py

# 4. 테스트 화면 (다른 터미널)
streamlit run app.py
```

```bash
# 단건 응답
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "query": "이대 12년 특례 알려주세요"}'
# 응답 형식: {"answer": "..."}

# 스트리밍 응답 (/chat-stream): 한 줄에 JSON 하나
# {"token": "..."}
# {"status": "done"}
```

```bash
# Docker 로 실행
docker build -t admission-rag -f dockerfile/es_rag_dock .
docker run -p 8001:8000 --env-file .env admission-rag

# PDF 파싱 결과를 S3 에 저장
python -m utils.rag_pdf_pipeline --step parse-only

# 부하 테스트
locust -f eval/locustfile.py --host http://localhost:8000
```

`config/config.yaml`의 구글 시트 주소, Drive 폴더, S3 버킷은 본인 값으로 바꿔야 한다. 위 명령은 코드에 맞춰 적은 것으로, 유료 API와 외부 DB가 필요해 이 문서를 쓰면서 다시 실행하지는 않았다.

<br>

## 7. 한계점 및 추후 개선 과제

**한계점**
- **모집요강 PDF가 답변에 쓰이지 않는다**: 서버는 질문 · 답변 시트로 만든 `kgs_index`만 검색한다. PDF는 `susi_index`나 파서별 색인으로 따로 가고, `rag_pdf_pipeline.py`의 `--step full`은 실행 부분이 주석이라 색인까지 가지 않는다
- **실험의 최적값과 서버 설정이 다르다**: 가장 좋았던 비율은 BM25 0.6 : 벡터 0.4인데 `config.yaml`은 `[0.4, 0.6]`이고, 코드에서 앞의 값이 BM25에 걸린다. 형태소 검색도 `morph: False`로 꺼져 있다 (5.3에서 BM25 단독 0.820 → 0.572)
- **평가 질문이 색인에서 나왔다**: 검색 평가는 색인의 질문을 바꿔 쓴 것이고 정답이 모두 든 1,001건 안에서 찾았다. 답변 평가는 색인의 질문 그대로다. 실제 사용자 질문이나 색인에 없는 질문의 성능은 미측정이다
- **재순위화와 필터의 효과를 따로 재지 않았다**: 켜고 끈 비교가 없다. 재순위화 모델이 5건만 돌려주므로, 대학 수에 따라 문서를 늘리는 코드(5 + 대학 수 × 2)도 효과가 없다
- **답변에 출처가 붙지 않는다**: LLM에 본문만 넘기고 대학 · 연도 · 쪽 번호는 넘기지 않는다
- **응답 시간 기록이 없다**: 부하 테스트 코드만 있고 결과가 없다
- **테스트 화면이 스트리밍을 풀지 못한다**: `app.py`는 `/chat-stream`의 JSON 줄을 해석하지 않아 기본 주소가 `/chat`이다. 화면의 "첫 응답" 시간은 첫 토큰 시간이 아니다
- **적재 명령이 Windows 전용이다**: `rag_prep_upload.py`의 실행 부분이 모두 Windows 조건문 안에 있어 다른 운영체제에서는 아무 일 없이 끝난다
- **평가를 그대로 다시 돌릴 수 없다**: 바꿔 쓴 질의셋이 저장소에 없고, 검색 평가 노트북이 불러오는 모듈 일부(`rag_utils_open`, `rag_utils_wv` 등)는 `utils/` 밖에 있거나 없다

**추후 개선 과제**
- `config.yaml`을 0.6 : 0.4, `morph: True`로 바꾸고, 필터 · 재순위화까지 켠 전체 흐름으로 다시 잰다
- PDF 색인을 켜고 `kgs_index`와 함께 검색하게 한다. 대학 · 연도 · 쪽 번호를 프롬프트에 넣어 출처를 표시한다
- 색인에 없는 실제 질문으로 평가셋을 따로 만들고, 일부는 사람이 채점해 LLM 점수와 비교한다
- 대학명이 없는 질문은 되묻거나 전체 문서에서 찾게 한다
- 재순위화 모델이 돌려주는 건수를 대학 수에 맞춰 늘린다
- Locust를 돌려 TTFT와 전체 응답 시간을 남긴다
- 운영체제 조건문을 고치고 빠진 의존성을 `requirements.txt`에 넣는다

<br>
