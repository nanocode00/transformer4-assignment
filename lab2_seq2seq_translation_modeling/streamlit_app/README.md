# Streamlit 한국어 → 영어 번역기

## 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

이 디렉토리는 앱 실행에 필요한 코드, 의존성 목록, 모델 체크포인트를 포함합니다.

- `app.py`: Streamlit UI와 모델 추론 코드
- `requirements.txt`: Python 의존성
- `seq2seq_best_word_model.pt`: 학습된 모델과 vocab 체크포인트
