# Movie Review Explorer

TMDB의 영화 목록·검색·리뷰 데이터를 활용하는 Streamlit 리뷰 분석 앱입니다.

## 제공 기능

- 인기, 현재 상영, 평점 높은 영화, 개봉 예정작 그리드
- 한국어·원제 영화 검색
- 포스터 카드에서 URL이 구분되는 영화 상세 화면으로 이동
- 목록으로 돌아가기와 상세 화면 새로고침 상태 유지
- TMDB 리뷰 자동 수집
- 한국어 형태소 및 영문 키워드 빈도 분석
- 상위 키워드 차트, 워드클라우드, CSV 다운로드
- 원문 리뷰 테이블

## 설정

1. [TMDB API 설정](https://www.themoviedb.org/settings/api)에서 API Read Access
   Token을 발급합니다.
2. 예제 파일을 복사합니다.

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

3. `.streamlit/secrets.toml`의 값을 실제 토큰으로 변경합니다. 이 파일은 Git에
   포함하지 마세요. 또는 `TMDB_ACCESS_TOKEN` 환경변수를 사용할 수 있습니다.

## 실행

```bash
cd streamlit_app
/home/nanocode/miniconda3/envs/est/bin/python -m streamlit run app.py
```

TMDB 텍스트 리뷰는 작품별 편차가 크며, 한국 작품도 영문 리뷰만 있거나 리뷰가 없을
수 있습니다. 앱은 리뷰의 한글/영문 문자 비율을 기준으로 분석기를 자동 선택합니다.

This product uses the TMDB API but is not endorsed or certified by TMDB.
