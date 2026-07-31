# Image to Alt Text Streamlit 앱

샘플 COCO 이미지 또는 업로드한 이미지에서 BLIP 영어 캡션을 생성하고,
NLLB-200으로 한국어 번역과 접근성용 `alt` 텍스트를 제공합니다.

## 실행

```bash
cd "2. Transformer/practice_transformer4/lab9_image_captioning"
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

모델은 첫 실행 때 Hugging Face 캐시에서 불러옵니다. 이미 노트북에서 모델을
다운로드했다면 같은 사용자 계정의 캐시를 재사용합니다.

자동 생성 결과는 이미지의 사람·사물·행동을 잘못 설명할 수 있으므로 실제
서비스에 게시하기 전에 반드시 사람이 검토해야 합니다.
