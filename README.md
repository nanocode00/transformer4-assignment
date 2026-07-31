# Transformer Practice 통합 앱

네 개의 실습 앱을 하나의 Streamlit 멀티페이지 앱으로 실행합니다.

## 로컬 실행

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

영화 리뷰 분석을 사용하려면 프로젝트 루트에 `.streamlit/secrets.toml`을 만들고
다음 값을 추가합니다.

```toml
TMDB_ACCESS_TOKEN = "TMDB Read Access Token"
```

## Streamlit Community Cloud 배포

1. 이 디렉터리와 하위 데이터/모델 파일을 GitHub 저장소에 push합니다.
2. Community Cloud에서 저장소와 브랜치를 선택합니다.
3. **Main file path**를 아래와 같이 지정합니다.

   `2. Transformer/practice_transformer4/app.py`

4. **Advanced settings → Secrets**에 다음을 등록합니다.

   ```toml
   TMDB_ACCESS_TOKEN = "TMDB Read Access Token"
   ```

5. Deploy를 누릅니다.

CLIP과 BLIP는 처음 해당 페이지를 사용할 때 다운로드되므로 첫 실행에는 시간이
걸립니다. 각 페이지는 선택할 때만 실행되어 여러 대형 모델을 동시에 메모리에
올리지 않습니다.

이미지 캡셔닝의 한국어 번역에는 Git LFS로 저장된 INT8 NLLB 모델을 사용합니다.
저장소를 직접 clone할 때는 Git LFS가 설치되어 있어야 하며, Community Cloud는
배포 과정에서 LFS 파일을 내려받습니다.
