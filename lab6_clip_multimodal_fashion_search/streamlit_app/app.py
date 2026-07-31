from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

import clip


APP_DIR = Path(__file__).resolve().parent
CATALOG_PATH = APP_DIR / "catalog.csv"
EMBEDDINGS_PATH = APP_DIR / "catalog_embeddings.npz"
MODEL_NAME = "ViT-B/16"


st.set_page_config(
    page_title="Style Finder",
    page_icon="SF",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2.2rem;}
    [data-testid="stMetricValue"] {font-size: 1.15rem;}
    .product-meta {color: #6b7280; font-size: 0.9rem; margin-bottom: 0.2rem;}
    .score {color: #b42318; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="CLIP 모델을 불러오는 중입니다...")
def load_model() -> tuple[torch.nn.Module, object, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()
    return model, preprocess, device


@st.cache_data(show_spinner=False)
def load_catalog(catalog_path: str, catalog_version: int) -> pd.DataFrame:
    # catalog_version은 CSV가 교체될 때 Streamlit 캐시를 무효화하기 위한 값입니다.
    del catalog_version
    catalog = pd.read_csv(catalog_path, keep_default_na=False)
    required = {
        "id",
        "name",
        "category",
        "description",
        "clip_prompt",
        "price",
        "image_path",
        "product_url",
    }
    missing = required.difference(catalog.columns)
    if missing:
        raise ValueError(f"catalog.csv에 필요한 열이 없습니다: {sorted(missing)}")

    catalog["resolved_image_path"] = catalog["image_path"].map(
        lambda value: str((APP_DIR / value).resolve())
    )
    missing_images = catalog.loc[
        ~catalog["resolved_image_path"].map(lambda value: Path(value).is_file()),
        "image_path",
    ].tolist()
    if missing_images:
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {missing_images}")
    return catalog


@st.cache_data(show_spinner="상품 특징을 분석하는 중입니다...")
def build_catalog_embeddings(
    image_paths: tuple[str, ...],
    prompts: tuple[str, ...],
    _model: torch.nn.Module,
    _preprocess: object,
    device: str,
) -> np.ndarray:
    image_vectors: list[np.ndarray] = []
    batch_size = 32

    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch_tensors = []
            for image_path in batch_paths:
                with Image.open(image_path) as image:
                    batch_tensors.append(_preprocess(image.convert("RGB")))

            image_input = torch.stack(batch_tensors).to(device)
            image_feature = _model.encode_image(image_input)
            image_feature /= image_feature.norm(dim=-1, keepdim=True)
            image_vectors.append(image_feature.cpu().float().numpy())

        text_vectors: list[np.ndarray] = []
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            text_input = clip.tokenize(list(batch_prompts), truncate=True).to(device)
            text_feature = _model.encode_text(text_input)
            text_feature /= text_feature.norm(dim=-1, keepdim=True)
            text_vectors.append(text_feature.cpu().float().numpy())

    image_matrix = np.concatenate(image_vectors)
    text_matrix = np.concatenate(text_vectors)
    combined = image_matrix + text_matrix
    combined /= np.linalg.norm(combined, axis=1, keepdims=True)
    return combined


@st.cache_data(show_spinner=False)
def load_precomputed_embeddings(
    embeddings_path: str,
    expected_ids: tuple[str, ...],
) -> np.ndarray | None:
    path = Path(embeddings_path)
    if not path.is_file():
        return None

    with np.load(path) as saved:
        saved_ids = tuple(saved["ids"].astype(str))
        saved_model = str(saved["model"])
        embeddings = saved["embeddings"].astype(np.float32)

    if saved_ids != expected_ids or saved_model != MODEL_NAME:
        return None
    return embeddings


def encode_text_query(
    query: str,
    model: torch.nn.Module,
    device: str,
) -> np.ndarray:
    with torch.no_grad():
        tokens = clip.tokenize([query], truncate=True).to(device)
        feature = model.encode_text(tokens)
        feature /= feature.norm(dim=-1, keepdim=True)
    return feature.cpu().float().numpy().squeeze()


def encode_image_query(
    uploaded_file: object,
    model: torch.nn.Module,
    preprocess: object,
    device: str,
) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(uploaded_file).convert("RGB")
    with torch.no_grad():
        image_input = preprocess(image).unsqueeze(0).to(device)
        feature = model.encode_image(image_input)
        feature /= feature.norm(dim=-1, keepdim=True)
    return image, feature.cpu().float().numpy().squeeze()


def render_product_card(product: pd.Series) -> None:
    st.image(product["resolved_image_path"], width="stretch")
    st.markdown(f"#### {product['name']}")
    st.markdown(
        f"<div class='product-meta'>{product['category']} · "
        f"데모 가격 {int(product['price']):,}원</div>",
        unsafe_allow_html=True,
    )
    st.caption(product["description"])
    st.markdown(
        f"<span class='score'>유사도 {product['similarity']:.1%}</span>",
        unsafe_allow_html=True,
    )
    if product["product_url"]:
        st.link_button("상품 페이지 보기", product["product_url"], width="stretch")


st.title("Style Finder")
st.write("자연어 또는 사진 한 장으로 사전 수집된 패션 카탈로그를 검색합니다.")

try:
    catalog = load_catalog(
        str(CATALOG_PATH),
        CATALOG_PATH.stat().st_mtime_ns,
    )
    model, preprocess, device = load_model()
    catalog_embeddings = load_precomputed_embeddings(
        str(EMBEDDINGS_PATH),
        tuple(catalog["id"].astype(str)),
    )
    if catalog_embeddings is None:
        catalog_embeddings = build_catalog_embeddings(
            tuple(catalog["resolved_image_path"]),
            tuple(catalog["clip_prompt"]),
            model,
            preprocess,
            device,
        )
except Exception as error:
    st.error(f"앱 초기화에 실패했습니다: {error}")
    st.stop()

with st.sidebar:
    st.header("앱 정보")
    st.metric("현재 카탈로그", f"{len(catalog):,}개")
    source_names = ", ".join(sorted(catalog["source"].dropna().unique()))
    st.caption(f"데이터 출처: {source_names}")
    st.caption(f"모델: CLIP {MODEL_NAME}")
    st.caption(f"실행 장치: {device.upper()}")
    st.caption(
        "상품 임베딩: "
        + ("사전 계산 파일" if EMBEDDINGS_PATH.is_file() else "실행 시 계산")
    )
    st.caption("이미지: Clothing Dataset (CC0 1.0)")
    st.caption("표시 가격은 UI 확인용 데모 값입니다.")

query_vector: np.ndarray | None = None
search_type = st.radio(
    "검색 방식",
    ["텍스트로 검색", "이미지로 검색"],
    horizontal=True,
)

if search_type == "텍스트로 검색":
    query = st.text_input(
        "원하는 스타일을 설명해 주세요",
        value="an elegant minimal black outfit",
        placeholder="예: a casual summer outfit with white sneakers",
    )
    st.caption("현재 CLIP 모델 특성상 영어 설명에서 검색 품질이 더 좋습니다.")
    if query.strip():
        query_vector = encode_text_query(query.strip(), model, device)
else:
    uploaded_file = st.file_uploader(
        "검색 기준이 될 패션 이미지를 올려 주세요",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded_file is not None:
        query_image, query_vector = encode_image_query(
            uploaded_file,
            model,
            preprocess,
            device,
        )
        preview_col, info_col = st.columns([1, 3])
        with preview_col:
            st.image(query_image, caption="검색 이미지", width="stretch")
        with info_col:
            st.info("업로드한 이미지와 시각적·의미적으로 가까운 상품을 찾습니다.")

categories = sorted(catalog["category"].unique())
price_limit = int(catalog["price"].max())

with st.container(border=True):
    st.markdown("**검색 조건**")
    category_col, price_col, count_col = st.columns([1.5, 1, 0.8])
    with category_col:
        selected_categories = st.multiselect(
            "카테고리",
            categories,
            default=categories,
        )
    with price_col:
        max_price = st.slider(
            "최대 가격",
            min_value=0,
            max_value=price_limit,
            value=price_limit,
            step=10_000,
            format="%d원",
        )
    with count_col:
        result_count = st.slider(
            "결과 개수",
            min_value=1,
            max_value=min(12, len(catalog)),
            value=min(6, len(catalog)),
        )

filtered_mask = catalog["category"].isin(selected_categories) & (
    catalog["price"] <= max_price
)

if query_vector is None:
    st.info("검색어를 입력하거나 이미지를 업로드해 주세요.")
elif not filtered_mask.any():
    st.warning("현재 필터 조건에 맞는 상품이 없습니다.")
else:
    similarities = catalog_embeddings @ query_vector
    results = catalog.loc[filtered_mask].copy()
    results["similarity"] = similarities[filtered_mask.to_numpy()]
    results = results.sort_values("similarity", ascending=False).head(result_count)

    st.subheader(f"추천 결과 {len(results)}개")
    columns = st.columns(3)
    for index, (_, product) in enumerate(results.iterrows()):
        with columns[index % 3]:
            render_product_card(product)

st.divider()
st.markdown("#### 데이터 출처")
st.markdown(
    """
    - **이미지·의류 분류:** [Clothing Dataset](https://github.com/alexeygrigorev/clothing-dataset)
    - **라이선스:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
    - **카탈로그 구성:** 원본 데이터에서 카테고리별로 표본 300장을 사전 수집
    - **가격:** 실제 상품 가격이 아닌 화면 구성 확인용 데모 값

    이 앱은 실행 중 원본 사이트나 쇼핑몰을 실시간으로 크롤링하지 않습니다.
    """
)
