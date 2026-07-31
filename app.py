"""Transformer 실습 4종을 묶는 Streamlit Community Cloud 진입점."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent


def run_app(relative_path: str) -> None:
    """기존 앱을 해당 앱 디렉터리의 import 문맥에서 실행한다."""
    app_path = ROOT / relative_path / "streamlit_app" / "app.py"
    app_dir = str(app_path.parent)
    sys.path.insert(0, app_dir)
    try:
        runpy.run_path(str(app_path), run_name="__main__")
    finally:
        if sys.path and sys.path[0] == app_dir:
            sys.path.pop(0)


def movie_reviews() -> None:
    run_app("lab1_korean_movie_review_analysis")


def translation() -> None:
    run_app("lab2_seq2seq_translation_modeling")


def fashion_search() -> None:
    run_app("lab6_clip_multimodal_fashion_search")


def image_captioning() -> None:
    run_app("lab9_image_captioning")


pages = {
    "자연어 처리": [
        st.Page(movie_reviews, title="영화 리뷰 분석", icon="🎬", default=True),
        st.Page(translation, title="한영 번역", icon="🌐"),
    ],
    "멀티모달": [
        st.Page(fashion_search, title="패션 검색", icon="👗"),
        st.Page(image_captioning, title="이미지 캡셔닝", icon="🖼️"),
    ],
}

navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
