from __future__ import annotations

import base64
import ctypes
import gc
import html
from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
import ctranslate2
from PIL import Image
from transformers import (
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
)


APP_DIR = Path(__file__).resolve().parent
LAB_DIR = APP_DIR.parent
SAMPLE_DIR = LAB_DIR / "coco_images"
BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
NLLB_MODEL_DIR = APP_DIR / "nllb-200-distilled-600M-int8"


st.set_page_config(
    page_title="Image to Alt Text",
    page_icon="🖼️",
    layout="wide",
)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_caption_model(device: str):
    processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(
        BLIP_MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)
    model.eval()
    return processor, model


def load_translation_model():
    if not (NLLB_MODEL_DIR / "model.bin").is_file():
        raise FileNotFoundError(
            "INT8 NLLB 모델을 찾을 수 없습니다. Git LFS 파일이 내려받아졌는지 확인하세요."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        NLLB_MODEL_DIR,
        src_lang="eng_Latn",
    )
    model = ctranslate2.Translator(
        str(NLLB_MODEL_DIR),
        device="cpu",
        compute_type="int8",
        inter_threads=1,
        intra_threads=2,
    )
    return tokenizer, model


def generate_english_caption(
    image: Image.Image,
    processor: BlipProcessor,
    model: BlipForConditionalGeneration,
    device: str,
) -> str:
    inputs = processor(image, return_tensors="pt").to(device, dtype=model.dtype)
    with torch.inference_mode():
        tokens = model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=4,
        )
    return processor.decode(tokens[0], skip_special_tokens=True).strip()


def translate_to_korean(
    text: str,
    tokenizer: AutoTokenizer,
    model: ctranslate2.Translator,
) -> str:
    source_tokens = tokenizer.convert_ids_to_tokens(
        tokenizer.encode(text, truncation=True)
    )
    result = model.translate_batch(
        [source_tokens],
        target_prefix=[["kor_Hang"]],
        beam_size=4,
        max_decoding_length=64,
    )[0]
    target_tokens = result.hypotheses[0][1:]
    target_ids = tokenizer.convert_tokens_to_ids(target_tokens)
    return tokenizer.decode(target_ids, skip_special_tokens=True).strip()


def release_model_memory(device: str) -> None:
    """사용이 끝난 모델 메모리를 다음 모델을 로드하기 전에 반환한다."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    else:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def clean_alt_text(text: str) -> str:
    """Remove redundant visual prefixes and finish the alt text cleanly."""
    cleaned = text.strip()
    for prefix in ("a photo of ", "an image of ", "a picture of "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned.rstrip(" .") + "."


def html_example(alt_text: str) -> str:
    return f'<img src="image.jpg" alt="{html.escape(alt_text, quote=True)}">'


def image_data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def accessible_image_html(image: Image.Image, alt_text: str) -> str:
    safe_alt = html.escape(alt_text, quote=True)
    return (
        '<figure style="margin:0">'
        f'<img src="{image_data_uri(image)}" alt="{safe_alt}" '
        'style="display:block;width:100%;max-height:520px;'
        'object-fit:contain;border-radius:14px">'
        f'<figcaption style="margin-top:10px;color:#666">alt="{safe_alt}"</figcaption>'
        "</figure>"
    )


def downloadable_html(image: Image.Image, alt_text: str, title: str) -> str:
    safe_alt = html.escape(alt_text, quote=True)
    safe_title = html.escape(title)
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    body {{ max-width: 960px; margin: 40px auto; padding: 0 20px;
            font-family: system-ui, sans-serif; }}
    img {{ display: block; width: 100%; height: auto; border-radius: 14px; }}
  </style>
</head>
<body>
  <img src="{image_data_uri(image)}" alt="{safe_alt}">
</body>
</html>
"""


st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2.2rem;}
    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 0.7rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Image to Alt Text")
st.caption("이미지를 이해하고, 영어·한국어 캡션과 접근성용 대체 텍스트를 만듭니다.")

device = get_device()
sample_paths = sorted(SAMPLE_DIR.glob("*.jpg"))

st.subheader("1. 이미지 선택")
input_method = st.segmented_control(
    "입력 방식",
    ("샘플 이미지", "이미지 업로드"),
    default="샘플 이미지",
    label_visibility="collapsed",
)

selected_path: Path | None = None
uploaded_file = None

if input_method == "샘플 이미지":
    if not sample_paths:
        st.warning("coco_images 폴더에 샘플 이미지가 없습니다.")
    else:
        selected_path = Path(
            st.selectbox(
                "COCO 샘플",
                sample_paths,
                format_func=lambda path: path.stem.replace("COCO_val2014_", "COCO "),
            )
        )
elif input_method == "이미지 업로드":
    uploaded_file = st.file_uploader(
        "JPG, PNG 또는 WebP 이미지를 올려주세요.",
        type=("jpg", "jpeg", "png", "webp"),
    )

with st.sidebar:
    st.header("모델 정보")
    st.caption(f"실행 장치: `{device.upper()}`")
    st.markdown(
        """
        **이미지 캡셔닝**  
        BLIP image-captioning base

        **한국어 번역**  
        NLLB-200 distilled 600M · INT8
        """
    )

image: Image.Image | None = None
image_name = ""
if selected_path is not None:
    image = Image.open(selected_path).convert("RGB")
    image_name = selected_path.name
elif uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_name = uploaded_file.name

if image is None:
    st.info("왼쪽에서 샘플 이미지를 선택하거나 이미지를 업로드하세요.")
    st.stop()

preview_col, result_col = st.columns((1.05, 1), gap="large")

with preview_col:
    st.subheader("2. 이미지 미리보기")
    st.image(image, caption=image_name, use_container_width=True)

with result_col:
    st.subheader("3. 캡션 생성")
    if st.button("이미지 분석하기", type="primary", use_container_width=True):
        try:
            with st.status("모델을 준비하고 있습니다.", expanded=True) as status:
                st.write("다른 페이지의 모델 캐시 해제")
                st.cache_resource.clear()
                release_model_memory(device)

                st.write("BLIP 이미지 캡셔닝 모델 로드")
                processor, caption_model = load_caption_model(device)
                english_caption = generate_english_caption(
                    image, processor, caption_model, device
                )

                st.write("BLIP 모델 메모리 해제")
                del processor, caption_model
                release_model_memory(device)

                st.write("INT8 NLLB 영→한 번역 모델 로드")
                tokenizer, translation_model = load_translation_model()
                status.update(label="한국어 캡션을 생성하고 있습니다.", state="running")
                korean_caption = translate_to_korean(
                    english_caption, tokenizer, translation_model
                )
                del tokenizer, translation_model
                release_model_memory(device)
                status.update(label="분석이 완료되었습니다.", state="complete")

            st.session_state["caption_result"] = {
                "image_name": image_name,
                "english": english_caption,
                "korean": korean_caption,
            }
        except Exception as error:
            st.error(f"캡션 생성 중 오류가 발생했습니다: {error}")

    result = st.session_state.get("caption_result")
    if result and result["image_name"] == image_name:
        st.text_area(
            "English caption",
            result["english"],
            height=90,
            disabled=True,
        )
        st.text_area(
            "한국어 캡션",
            result["korean"],
            height=90,
            disabled=True,
        )

if result and result["image_name"] == image_name:
    st.divider()
    st.subheader("4. 한글 접근성 텍스트 적용")
    st.write(
        "스크린 리더가 이미지 대신 읽을 수 있도록 핵심 장면을 간결하게 제공합니다. "
        "게시 전에는 실제 맥락과 고유명사, 중요한 세부 정보가 맞는지 확인하세요."
    )

    korean_alt = clean_alt_text(result["korean"])
    applied_alt = st.text_area(
        "이미지에 적용할 한글 alt",
        korean_alt,
        height=100,
        help="필요하면 문맥에 맞게 수정하세요. 아래 미리보기와 다운로드 파일에 즉시 반영됩니다.",
    )

    preview_tab, code_tab = st.tabs(("적용 미리보기", "HTML 코드"))
    with preview_tab:
        st.markdown(
            accessible_image_html(image, applied_alt),
            unsafe_allow_html=True,
        )
        st.caption(
            "화면에는 이미지가 그대로 보이지만, 스크린 리더는 위 이미지의 한글 alt를 읽습니다."
        )

    with code_tab:
        st.code(html_example(applied_alt), language="html")

    st.download_button(
        "한글 alt가 적용된 HTML 다운로드",
        data=downloadable_html(image, applied_alt, image_name),
        file_name=f"{Path(image_name).stem}_accessible.html",
        mime="text/html",
        use_container_width=True,
    )

    st.warning(
        "자동 생성 캡션은 사람, 사물, 행동을 잘못 식별할 수 있습니다. "
        "정보 전달에 중요한 이미지라면 사람이 검토한 뒤 사용하세요.",
        icon="⚠️",
    )
