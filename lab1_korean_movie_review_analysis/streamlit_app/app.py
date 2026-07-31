from __future__ import annotations

import html
import os
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from review_analysis import frequency_figure, tokenize_and_count, wordcloud_figure
from tmdb_client import TMDBClient, TMDBError, poster_url


st.set_page_config(
    page_title="Movie Review Explorer",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1280px; padding-top: 1.5rem; }
    div[data-testid="stImage"] img {
        width: 100%;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        border-radius: .5rem;
    }
    .poster-placeholder {
        display: flex;
        width: 100%;
        aspect-ratio: 2 / 3;
        align-items: center;
        justify-content: center;
        border-radius: .5rem;
        background: rgba(128, 128, 128, .12);
        color: var(--text-color);
        font-size: 2.5rem;
    }
    .movie-title {
        display: -webkit-box;
        height: 3.4rem;
        margin-top: .55rem;
        overflow: hidden;
        font-weight: 700;
        line-height: 1.45;
        -webkit-box-orient: vertical;
        -webkit-line-clamp: 2;
    }
    .movie-meta {
        display: -webkit-box;
        height: 3rem;
        overflow: hidden;
        color: var(--text-color);
        opacity: .72;
        font-size: .88rem;
        line-height: 1.45;
        margin-bottom: .35rem;
        -webkit-box-orient: vertical;
        -webkit-line-clamp: 2;
    }
    .hero-title { font-size: 2.6rem; font-weight: 800; letter-spacing: -.04em; }
    .muted { color: var(--text-color); opacity: .72; }
    div.stButton > button { width: 100%; }
    .movie-link {
        display: inline-block;
        width: 100%;
        padding: .45rem .75rem;
        border: 1px solid rgba(128, 128, 128, .4);
        border-radius: .5rem;
        color: var(--text-color) !important;
        text-align: center;
        text-decoration: none !important;
        line-height: 1.6;
    }
    .movie-link:hover {
        border-color: #e50914;
        color: #e50914 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_access_token() -> str:
    try:
        return str(st.secrets["TMDB_ACCESS_TOKEN"]).strip()
    except (KeyError, FileNotFoundError):
        token = os.getenv("TMDB_ACCESS_TOKEN", "").strip()
        if token:
            return token

        # 통합 앱에서 실행해도 기존 하위 앱의 로컬 secrets를 사용할 수 있게 한다.
        local_secrets = Path(__file__).with_name(".streamlit") / "secrets.toml"
        if local_secrets.is_file():
            with local_secrets.open("rb") as secrets_file:
                return str(
                    tomllib.load(secrets_file).get("TMDB_ACCESS_TOKEN", "")
                ).strip()
        return ""


@st.cache_data(ttl=3600, show_spinner=False)
def load_movie_list(token: str, category: str, page: int):
    return TMDBClient(token).movie_list(category, page)


@st.cache_data(ttl=3600, show_spinner=False)
def search_movies(token: str, query: str, page: int):
    return TMDBClient(token).search_movies(query, page)


@st.cache_data(ttl=3600, show_spinner=False)
def load_movie_details(token: str, movie_id: int):
    return TMDBClient(token).movie_details(movie_id)


@st.cache_data(ttl=3600, show_spinner=False)
def load_reviews(token: str, movie_id: int, max_pages: int):
    return TMDBClient(token).movie_reviews(movie_id, max_pages)


@st.cache_data(ttl=3600, show_spinner=False)
def load_review_counts(token: str, movie_ids: tuple[int, ...]) -> dict[int, int | None]:
    def fetch_count(movie_id: int) -> tuple[int, int | None]:
        try:
            client = TMDBClient(token)
            try:
                count = client.movie_review_count(movie_id)
            except AttributeError:
                # Streamlit 핫 리로드가 이전 TMDBClient 클래스를 유지한 경우의 호환 처리
                payload = client._get(f"/movie/{movie_id}/reviews", page=1)
                count = int(payload.get("total_results", 0))
            return movie_id, count
        except (TMDBError, TypeError, ValueError):
            return movie_id, None

    counts: dict[int, int | None] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(movie_ids) or 1)) as executor:
        futures = [executor.submit(fetch_count, movie_id) for movie_id in movie_ids]
        for future in as_completed(futures):
            movie_id, count = future.result()
            counts[movie_id] = count
    return counts


def clear_selected_movie():
    st.session_state.pop("selected_movie_id", None)
    if "movie" in st.query_params:
        del st.query_params["movie"]


def movie_grid(
    movies: list[dict],
    review_counts: dict[int, int | None],
    columns: int = 5,
):
    if not movies:
        st.info("표시할 영화가 없습니다.")
        return
    for start in range(0, len(movies), columns):
        cols = st.columns(columns)
        for col, movie in zip(cols, movies[start : start + columns]):
            with col:
                image = poster_url(movie.get("poster_path"), "w342")
                if image:
                    st.image(image, use_container_width=True)
                else:
                    st.markdown(
                        '<div class="poster-placeholder" title="포스터 없음">🎞️</div>',
                        unsafe_allow_html=True,
                    )
                title = html.escape(movie.get("title") or movie.get("original_title") or "제목 없음")
                year = (movie.get("release_date") or "----")[:4]
                rating = float(movie.get("vote_average") or 0)
                vote_count = int(movie.get("vote_count") or 0)
                review_count = review_counts.get(int(movie["id"]))
                review_label = (
                    f"리뷰 {review_count:,}건"
                    if review_count is not None
                    else "리뷰 확인 불가"
                )
                st.markdown(f'<div class="movie-title">{title}</div>', unsafe_allow_html=True)
                st.markdown(
                    (
                        f'<div class="movie-meta">{year} · ⭐ {rating:.1f}'
                        f' · 평가 {vote_count:,}건 · {review_label}</div>'
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    (
                        f'<a class="movie-link" href="?movie={int(movie["id"])}" '
                        f'target="_self">리뷰 분석</a>'
                    ),
                    unsafe_allow_html=True,
                )


def render_movie_detail(token: str, movie_id: int):
    navigation_col, review_page_col = st.columns([4, 1])
    with navigation_col:
        st.button(
            "← 영화 목록으로 돌아가기",
            type="secondary",
            on_click=clear_selected_movie,
        )
    with review_page_col:
        max_pages = st.slider(
            "가져올 리뷰 페이지",
            1,
            10,
            st.session_state.get("review_pages", 3),
            help="페이지당 최대 20개의 TMDB 리뷰를 가져옵니다.",
        )
        st.session_state.review_pages = max_pages

    try:
        with st.spinner("영화 정보와 리뷰를 불러오는 중입니다..."):
            movie = load_movie_details(token, movie_id)
            reviews = load_reviews(token, movie_id, max_pages)
    except TMDBError as exc:
        st.error(f"영화 정보를 불러오지 못했습니다: {exc}")
        return

    st.divider()
    poster_col, info_col = st.columns([1, 3])
    with poster_col:
        image = poster_url(movie.get("poster_path"))
        if image:
            st.image(image, use_container_width=True)
    with info_col:
        st.markdown(
            f'<div class="hero-title">{html.escape(movie.get("title", ""))}</div>',
            unsafe_allow_html=True,
        )
        original_title = movie.get("original_title")
        if original_title and original_title != movie.get("title"):
            st.caption(original_title)
        genres = " · ".join(item["name"] for item in movie.get("genres", []))
        runtime = movie.get("runtime")
        release_year = (movie.get("release_date") or "----")[:4]
        st.write(f"{release_year}  |  {genres or '장르 정보 없음'}  |  {runtime or '-'}분")
        metric_cols = st.columns(3)
        metric_cols[0].metric("TMDB 평점", f"{movie.get('vote_average', 0):.1f} / 10")
        metric_cols[1].metric("평가 수", f"{movie.get('vote_count', 0):,}")
        metric_cols[2].metric("수집 리뷰", f"{len(reviews):,}")
        st.write(movie.get("overview") or "한국어 줄거리 정보가 없습니다.")

    if not reviews:
        st.warning(
            "TMDB에 등록된 텍스트 리뷰가 없습니다. 다른 영화를 선택하거나 "
            "리뷰 페이지 범위를 늘려도 원본 리뷰가 없으면 분석할 수 없습니다."
        )
        return

    contents = [review.get("content", "") for review in reviews if review.get("content")]
    st.subheader("리뷰 키워드 분석")
    controls = st.columns(4)
    min_length = controls[0].slider("최소 단어 길이", 2, 6, 3)
    min_freq = controls[1].slider("최소 빈도", 1, 10, 2)
    top_n = controls[2].slider("표시 키워드", 10, 40, 20, 5)
    stopword_text = controls[3].text_input("추가 불용어", placeholder="단어, 단어")
    custom_stopwords = {
        word.strip() for word in stopword_text.split(",") if word.strip()
    }

    with st.spinner("리뷰 문장을 분석하는 중입니다..."):
        counter, language = tokenize_and_count(
            contents,
            min_length=min_length,
            min_freq=min_freq,
            custom_stopwords=custom_stopwords,
        )

    total_words = sum(counter.values())
    stats = st.columns(3)
    stats[0].metric("분석 언어", "한국어" if language == "ko" else "영어")
    stats[1].metric("분석 토큰", f"{total_words:,}")
    stats[2].metric("고유 키워드", f"{len(counter):,}")

    if not counter:
        st.info("현재 조건을 만족하는 키워드가 없습니다. 최소 빈도를 낮춰보세요.")
    else:
        chart_col, cloud_col = st.columns(2)
        with chart_col:
            fig = frequency_figure(counter, top_n)
            st.pyplot(fig, use_container_width=True)
        with cloud_col:
            fig = wordcloud_figure(counter)
            st.pyplot(fig, use_container_width=True)

        frequency_df = pd.DataFrame(
            counter.most_common(), columns=["키워드", "빈도"]
        )
        with st.expander("전체 키워드 빈도 보기"):
            st.dataframe(frequency_df, use_container_width=True, hide_index=True)
            st.download_button(
                "키워드 CSV 다운로드",
                frequency_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"movie_{movie_id}_keywords.csv",
                mime="text/csv",
            )

    st.subheader("원문 리뷰")
    review_rows = []
    for review in reviews:
        details = review.get("author_details") or {}
        created_at = review.get("created_at", "")
        try:
            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00")).date()
        except (ValueError, AttributeError):
            pass
        review_rows.append(
            {
                "작성자": review.get("author") or "익명",
                "작성일": str(created_at)[:10],
                "평점": details.get("rating"),
                "리뷰": review.get("content", ""),
            }
        )
    st.dataframe(pd.DataFrame(review_rows), use_container_width=True, hide_index=True)


st.title("🎬 Movie Review Explorer")
st.caption("TMDB 공개 데이터를 이용한 비공식 영화 리뷰 탐색·키워드 분석 앱")

token = get_access_token()
if not token:
    st.error("TMDB API Read Access Token이 필요합니다.")
    st.code(
        'mkdir -p .streamlit\n'
        'printf \'TMDB_ACCESS_TOKEN = "YOUR_TOKEN"\\n\' > .streamlit/secrets.toml',
        language="bash",
    )
    st.info("TMDB 계정의 API 설정에서 발급한 Read Access Token을 입력하세요.")
    st.stop()

query_movie_id = st.query_params.get("movie")
if query_movie_id:
    try:
        st.session_state.selected_movie_id = int(query_movie_id)
    except (TypeError, ValueError):
        st.session_state.pop("selected_movie_id", None)
        del st.query_params["movie"]
else:
    # URL을 탐색 상태의 기준으로 삼아 브라우저 뒤로가기도 목록으로 복귀시킨다.
    st.session_state.pop("selected_movie_id", None)

selected_movie_id = st.session_state.get("selected_movie_id")

if selected_movie_id:
    render_movie_detail(token, int(selected_movie_id))
else:
    search_query = st.text_input(
        "영화 검색",
        placeholder="한국어 또는 원제로 검색하세요",
        label_visibility="collapsed",
    )
    category_labels = {
        "인기 영화": "popular",
        "현재 상영작": "now_playing",
        "평점 높은 영화": "top_rated",
        "개봉 예정": "upcoming",
    }
    category_col, page_col = st.columns([5, 1])
    with category_col:
        selected_label = st.radio(
            "영화 목록",
            category_labels,
            horizontal=True,
        )
    with page_col:
        page = st.number_input(
            "목록 페이지",
            min_value=1,
            max_value=500,
            value=1,
        )

    try:
        if search_query.strip():
            st.subheader(f"‘{search_query.strip()}’ 검색 결과")
            payload = search_movies(token, search_query.strip(), int(page))
        else:
            st.subheader(selected_label)
            payload = load_movie_list(token, category_labels[selected_label], int(page))
        movies = payload.get("results", [])
        movie_ids = tuple(int(movie["id"]) for movie in movies)
        with st.spinner("영화별 리뷰 수를 확인하는 중입니다..."):
            review_counts = load_review_counts(token, movie_ids)
        movie_grid(movies, review_counts)
        total_pages = int(payload.get("total_pages", 1))
        st.caption(f"{int(page):,} / {total_pages:,} 페이지")
    except TMDBError as exc:
        st.error(f"영화 목록을 불러오지 못했습니다: {exc}")

st.divider()
st.caption(
    "This product uses the TMDB API but is not endorsed or certified by TMDB."
)
