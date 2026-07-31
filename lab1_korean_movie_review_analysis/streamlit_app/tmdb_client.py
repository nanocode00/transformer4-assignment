from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


API_BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p"


class TMDBError(RuntimeError):
    """TMDB 요청에 실패했을 때 발생하는 사용자 표시용 예외."""


@dataclass(frozen=True)
class TMDBClient:
    access_token: str
    timeout: int = 15

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "accept": "application/json",
        }
        try:
            response = requests.get(
                f"{API_BASE_URL}{path}",
                headers=headers,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            detail = ""
            if exc.response is not None:
                try:
                    detail = exc.response.json().get("status_message", "")
                except ValueError:
                    detail = exc.response.text[:200]
            raise TMDBError(detail or "TMDB 서버에 연결하지 못했습니다.") from exc
        return response.json()

    def movie_list(
        self, category: str = "popular", page: int = 1, language: str = "ko-KR"
    ) -> dict[str, Any]:
        allowed = {"popular", "now_playing", "top_rated", "upcoming"}
        if category not in allowed:
            raise ValueError(f"지원하지 않는 카테고리입니다: {category}")
        return self._get(
            f"/movie/{category}", language=language, region="KR", page=page
        )

    def search_movies(
        self, query: str, page: int = 1, language: str = "ko-KR"
    ) -> dict[str, Any]:
        return self._get(
            "/search/movie",
            query=query,
            include_adult="false",
            language=language,
            region="KR",
            page=page,
        )

    def movie_details(self, movie_id: int, language: str = "ko-KR") -> dict[str, Any]:
        return self._get(
            f"/movie/{movie_id}",
            language=language,
            append_to_response="credits",
        )

    def movie_reviews(self, movie_id: int, max_pages: int = 5) -> list[dict[str, Any]]:
        reviews: list[dict[str, Any]] = []
        page = 1
        while page <= max_pages:
            payload = self._get(f"/movie/{movie_id}/reviews", page=page)
            reviews.extend(payload.get("results", []))
            total_pages = min(int(payload.get("total_pages", 1)), max_pages)
            if page >= total_pages:
                break
            page += 1
        return reviews

    def movie_review_count(self, movie_id: int) -> int:
        payload = self._get(f"/movie/{movie_id}/reviews", page=1)
        return int(payload.get("total_results", 0))


def poster_url(path: str | None, size: str = "w500") -> str | None:
    return f"{IMAGE_BASE_URL}/{size}{path}" if path else None


def profile_url(path: str | None, size: str = "w185") -> str | None:
    return f"{IMAGE_BASE_URL}/{size}{path}" if path else None
