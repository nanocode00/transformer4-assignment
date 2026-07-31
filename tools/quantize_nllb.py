"""Hugging Face NLLB 모델을 CTranslate2 INT8 형식으로 변환한다."""

from __future__ import annotations

import argparse
from pathlib import Path

from ctranslate2.converters import TransformersConverter


DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "lab9_image_captioning"
    / "streamlit_app"
    / "nllb-200-distilled-600M-int8"
)
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NLLB 모델을 CPU 추론용 CTranslate2 INT8 모델로 변환합니다."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face 모델 ID 또는 로컬 경로 (기본값: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"변환 모델 저장 경로 (기본값: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="출력 디렉터리가 이미 존재하면 덮어씁니다.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()

    converter = TransformersConverter(
        args.model,
        copy_files=TOKENIZER_FILES,
        low_cpu_mem_usage=True,
    )
    converted_path = converter.convert(
        str(output_dir),
        quantization="int8",
        force=args.force,
    )

    model_path = Path(converted_path)
    model_size_mb = sum(
        file.stat().st_size for file in model_path.rglob("*") if file.is_file()
    ) / (1024**2)
    print(f"변환 완료: {model_path}")
    print(f"모델 크기: {model_size_mb:,.1f} MB")
    print("Git LFS 대상: " + str(model_path / "model.bin"))


if __name__ == "__main__":
    main()
