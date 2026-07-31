# Transformer AI Playground

자연어 처리와 멀티모달 AI 실습 결과를 하나의 Streamlit 앱으로 구성한 프로젝트입니다.
영화 리뷰 분석, Seq2Seq 번역, CLIP 기반 패션 검색, 이미지 캡셔닝까지 서로 다른
Transformer 활용 사례를 사이드바에서 전환하며 체험할 수 있습니다.

## 주요 기능

### 🎬 영화 리뷰 분석

- TMDB의 인기·상영 중·평점순·개봉 예정 영화 탐색
- 영화별 평점, 평가 수, 텍스트 리뷰 조회
- 한국어·영어 리뷰 토큰화 및 키워드 빈도 분석
- 막대그래프와 WordCloud 시각화
- 분석 결과 CSV 다운로드

### 🌐 한국어 → 영어 번역

- 직접 학습한 GRU Encoder–Decoder 모델 사용
- Attention을 적용한 단어 단위 Seq2Seq 번역
- 입력·출력 토큰 및 미등록 어휘 확인
- 720개 문장으로 학습한 교육용 모델의 동작 과정 시연

### 👗 멀티모달 패션 검색

- 자연어 설명 또는 업로드 이미지로 패션 상품 검색
- OpenAI CLIP을 활용한 이미지·텍스트 공통 임베딩
- 카테고리, 가격, 결과 개수 필터
- CC0 의류 이미지 300개와 사전 계산 임베딩 사용

### 🖼️ 이미지 캡셔닝

- COCO 샘플 또는 사용자 이미지 업로드
- BLIP을 이용한 영어 이미지 캡션 생성
- INT8 NLLB-200을 이용한 한국어 번역
- 한국어 대체 텍스트(alt text) 편집 및 접근성 미리보기
- alt가 적용된 HTML 파일 다운로드

## 기술 구성

| 영역 | 기술 |
|---|---|
| Web UI | Streamlit |
| 데이터 분석 | Pandas, NumPy, Matplotlib, WordCloud, KoNLPy |
| 딥러닝 | PyTorch, Transformers |
| 번역 실습 | GRU Encoder–Decoder, Attention |
| 멀티모달 검색 | OpenAI CLIP |
| 이미지 캡셔닝 | Salesforce BLIP |
| 한국어 번역 | NLLB-200 distilled 600M, CTranslate2 INT8 |
| 외부 데이터 | TMDB API, COCO samples, Clothing Dataset |

## 실행 구조

각 페이지는 선택됐을 때만 실행됩니다. 대형 모델을 한꺼번에 메모리에 올리지 않으며,
이미지 캡셔닝에서는 다른 페이지의 모델 캐시를 먼저 비운 뒤 다음 순서로 처리합니다.

```text
이미지 입력
  → BLIP 영어 캡션 생성
  → BLIP 메모리 해제
  → INT8 NLLB 한국어 번역
  → NLLB 메모리 해제
  → 접근성용 alt text 생성
```

이 구조는 제한된 Streamlit Community Cloud 메모리에서도 여러 AI 기능을 하나의
앱으로 제공하기 위한 구성입니다.

## 로컬 실행

### 1. 저장소 내려받기

INT8 NLLB 가중치는 Git LFS로 관리됩니다.

```bash
git lfs install
git clone <REPOSITORY_URL>
cd transformer4-assignment
```

### 2. 패키지 설치

Python 3.11 환경을 권장합니다.

```bash
python -m pip install -r requirements.txt
```

### 3. TMDB 토큰 설정

영화 리뷰 분석을 사용하려면 `.streamlit/secrets.toml`에 TMDB Read Access Token을
등록합니다.

```toml
TMDB_ACCESS_TOKEN = "YOUR_TMDB_READ_ACCESS_TOKEN"
```

### 4. 앱 실행

```bash
streamlit run app.py
```

## Streamlit Community Cloud 배포

1. Git LFS 객체를 포함해 저장소를 GitHub에 push합니다.
2. Streamlit Community Cloud에서 저장소와 브랜치를 선택합니다.
3. Main file path를 `app.py`로 지정합니다.
4. Advanced settings의 Secrets에 `TMDB_ACCESS_TOKEN`을 등록합니다.
5. Python 버전은 3.11을 선택하고 배포합니다.

CLIP과 BLIP은 해당 기능을 처음 사용할 때 Hugging Face에서 다운로드되므로 최초
실행에는 시간이 걸릴 수 있습니다. INT8 NLLB 모델은 배포 시 Git LFS를 통해
저장소와 함께 내려받습니다.

## NLLB INT8 모델 변환

원본 NLLB 모델을 다시 양자화하려면 프로젝트 루트에서 다음 명령을 실행합니다.
변환 중에는 원본 모델 로딩으로 많은 메모리가 필요하므로 Cloud가 아닌 로컬
환경에서 실행하는 것을 권장합니다.

```bash
python tools/quantize_nllb.py --force
```

다른 모델이나 출력 경로를 사용하려면 옵션을 지정할 수 있습니다.

```bash
python tools/quantize_nllb.py \
  --model facebook/nllb-200-distilled-600M \
  --output-dir ./nllb-int8 \
  --force
```

생성되는 `model.bin`은 GitHub 일반 파일 제한을 초과하므로 Git LFS로 관리해야 합니다.

## 프로젝트 구조

```text
.
├── app.py                              # 통합 Streamlit 진입점
├── requirements.txt                   # 통합 Python 의존성
├── packages.txt                       # Cloud 시스템 패키지
├── lab1_korean_movie_review_analysis
│   └── streamlit_app                  # 영화 리뷰 분석
├── lab2_seq2seq_translation_modeling
│   └── streamlit_app                  # Seq2Seq 한영 번역
├── lab6_clip_multimodal_fashion_search
│   └── streamlit_app                  # CLIP 패션 검색
└── lab9_image_captioning
    └── streamlit_app                  # BLIP + INT8 NLLB 캡셔닝
```

## 참고 사항

- Seq2Seq 번역기는 소규모 교육용 데이터로 학습되어 상용 번역 수준의 정확도를
  제공하지 않습니다.
- 자동 생성 캡션과 대체 텍스트는 사람·사물·행동을 잘못 식별할 수 있으므로 중요한
  용도로 사용하기 전에 사람이 검토해야 합니다.
- NLLB-200 모델은 CC-BY-NC 4.0 라이선스를 따르며 비상업적·연구 목적에 적합합니다.
- 영화 리뷰 앱은 TMDB API를 사용하지만 TMDB가 보증하거나 인증한 서비스가 아닙니다.

## 데이터 및 모델 출처

- [TMDB API](https://developer.themoviedb.org/)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Salesforce BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)
- [Meta NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)
- [COCO](https://cocodataset.org/)
- [Clothing Dataset](https://github.com/alexeygrigorev/clothing-dataset)
