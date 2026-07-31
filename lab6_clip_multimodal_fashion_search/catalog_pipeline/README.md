# Style Finder Streamlit MVP

사전에 저장한 패션 이미지와 CSV 카탈로그를 CLIP으로 검색하는 데모 앱입니다.
실행 중 쇼핑몰을 크롤링하지 않습니다.

기본 카탈로그 이미지는
[Clothing Dataset](https://github.com/alexeygrigorev/clothing-dataset)의
CC0 1.0 데이터를 사용합니다. 화면의 가격은 실제 판매가가 아닌 UI 확인용
데모 값입니다.

## 실행

프로젝트에서 사용한 `est` 환경에는 필요한 패키지가 설치되어 있습니다.

```bash
cd "/home/nanocode/AI_Human_7th/2. Transformer/practice_transformer4/lab6_clip_multimodal_fashion_search"
/home/nanocode/miniconda3/envs/est/bin/streamlit run streamlit_app/app.py
```

별도 환경에서는 다음과 같이 설치합니다.

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

첫 실행 시 CLIP 모델을 내려받을 수 있습니다.

## CC0 카탈로그 다시 만들기

기본값은 카테고리별로 균형 있게 300장을 준비합니다.

```bash
python catalog_pipeline/prepare_cc0_catalog.py --limit 300
python catalog_pipeline/build_embeddings.py
```

카탈로그를 변경한 뒤에는 `build_embeddings.py`를 실행해 검색용 벡터를 다시
만드세요. 사전 계산 파일이 없거나 카탈로그 ID가 맞지 않으면 앱이 실행 중 직접
계산합니다.

## 카탈로그 교체

`catalog.csv`에서 다음 열을 유지하면 허가받은 실제 상품 데이터로 교체할 수 있습니다.

- `id`: 상품 고유 ID
- `name`: 화면에 표시할 상품명
- `category`: 필터용 카테고리
- `description`: 사용자에게 표시할 설명
- `clip_prompt`: CLIP 검색에 사용할 영문 상품 설명
- `price`: 정수 가격
- `image_path`: 사전에 저장한 로컬 이미지의 상대 경로
- `product_url`: 원본 상품 페이지 주소
- `source`: 데이터 출처 구분

상품 이미지는 실시간 원격 URL이 아니라 로컬에 사전 저장한 파일을 사용합니다.
