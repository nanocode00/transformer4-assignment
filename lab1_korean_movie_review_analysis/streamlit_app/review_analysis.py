from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import koreanize_matplotlib  # noqa: F401  # matplotlib 한국어 폰트 자동 설정
from konlpy.tag import Okt
from wordcloud import WordCloud


KOREAN_STOPWORDS = {
    "영화", "정말", "진짜", "평점", "너무", "그냥", "보고", "보다", "하다",
    "되다", "있다", "없다", "좋다", "같다", "이다", "작품", "생각", "느낌",
}
ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "if", "in", "is", "it",
    "its", "me", "movie", "my", "not", "of", "on", "or", "she", "so", "that",
    "the", "their", "them", "there", "they", "this", "to", "was", "we", "were",
    "what", "when", "which", "who", "with", "you", "your", "film", "one",
}


@lru_cache(maxsize=1)
def get_okt() -> Okt:
    return Okt()


def detect_language(texts: list[str]) -> str:
    combined = " ".join(texts)
    korean_count = len(re.findall(r"[가-힣]", combined))
    latin_count = len(re.findall(r"[A-Za-z]", combined))
    return "ko" if korean_count >= latin_count else "en"


def tokenize_and_count(
    texts: list[str],
    min_length: int = 2,
    min_freq: int = 1,
    custom_stopwords: set[str] | None = None,
) -> tuple[Counter, str]:
    language = detect_language(texts)
    custom_stopwords = custom_stopwords or set()
    tokens: list[str] = []

    if language == "ko":
        stopwords = KOREAN_STOPWORDS | custom_stopwords
        allowed_pos = {"Noun", "Verb", "Adjective"}
        for text in texts:
            clean = re.sub(r"[^가-힣\s]", " ", text)
            for morpheme, pos in get_okt().pos(clean, norm=True, stem=True):
                if (
                    pos in allowed_pos
                    and len(morpheme) >= min_length
                    and morpheme not in stopwords
                ):
                    tokens.append(morpheme)
    else:
        stopwords = ENGLISH_STOPWORDS | {word.lower() for word in custom_stopwords}
        for text in texts:
            words = re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())
            tokens.extend(
                word for word in words
                if len(word) >= min_length and word not in stopwords
            )

    counter = Counter(tokens)
    return Counter({word: count for word, count in counter.items() if count >= min_freq}), language


def frequency_figure(counter: Counter, top_n: int = 20):
    common = counter.most_common(top_n)
    if not common:
        return None
    words, frequencies = zip(*common)
    fig, ax = plt.subplots(figsize=(9, 6))
    positions = np.arange(len(words))
    ax.barh(positions, frequencies, color="#e50914")
    ax.set_yticks(positions, labels=words)
    ax.invert_yaxis()
    ax.set_xlabel("빈도")
    ax.set_title(f"상위 {len(words)}개 키워드")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def wordcloud_figure(counter: Counter):
    if not counter:
        return None
    font_path = None
    try:
        from matplotlib import font_manager

        font_path = font_manager.findfont("NanumGothic", fallback_to_default=False)
    except ValueError:
        pass
    cloud = WordCloud(
        width=1000,
        height=600,
        background_color="#111111",
        colormap="Reds",
        font_path=font_path,
    ).generate_from_frequencies(counter)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    return fig
