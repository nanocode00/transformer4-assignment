from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import pandas as pd
import requests
from PIL import Image


REPOSITORY_RAW = (
    "https://raw.githubusercontent.com/alexeygrigorev/clothing-dataset/master"
)
METADATA_URL = f"{REPOSITORY_RAW}/images.csv"
LICENSE_URL = f"{REPOSITORY_RAW}/LICENSE"

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PIPELINE_DIR.parent
APP_DIR = PROJECT_DIR / "streamlit_app"
SOURCE_DIR = PIPELINE_DIR / "source"
DATA_DIR = APP_DIR / "cc0_clothing"
IMAGE_DIR = DATA_DIR / "images"
CATALOG_PATH = APP_DIR / "catalog.csv"
EMBEDDINGS_PATH = APP_DIR / "catalog_embeddings.npz"

CATEGORY_INFO = {
    "dress": ("원피스", "드레스", "a fashion product photo of a dress"),
    "hat": ("액세서리", "모자", "a fashion product photo of a hat"),
    "longsleeve": ("상의", "긴소매 상의", "a fashion product photo of a long sleeve top"),
    "outwear": ("아우터", "아우터", "a fashion product photo of outerwear"),
    "pants": ("하의", "바지", "a fashion product photo of pants"),
    "shirt": ("상의", "셔츠", "a fashion product photo of a shirt"),
    "shoes": ("신발", "신발", "a fashion product photo of shoes"),
    "shorts": ("하의", "반바지", "a fashion product photo of shorts"),
    "skirt": ("하의", "스커트", "a fashion product photo of a skirt"),
    "t-shirt": ("상의", "티셔츠", "a fashion product photo of a t-shirt"),
}

DEMO_PRICE = {
    "dress": 89_000,
    "hat": 39_000,
    "longsleeve": 49_000,
    "outwear": 129_000,
    "pants": 69_000,
    "shirt": 59_000,
    "shoes": 99_000,
    "shorts": 49_000,
    "skirt": 59_000,
    "t-shirt": 39_000,
}


def download_bytes(url: str, timeout: int = 30) -> bytes:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def balanced_sample(metadata: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    normalized = metadata.copy()
    normalized["label_key"] = normalized["label"].str.strip().str.lower()
    supported = normalized[normalized["label_key"].isin(CATEGORY_INFO)].copy()
    labels = sorted(supported["label_key"].unique())
    if not labels:
        raise ValueError("지원하는 의류 카테고리를 원본 메타데이터에서 찾지 못했습니다.")

    per_category = max(1, limit // len(labels))

    parts = [
        group.sample(min(len(group), per_category), random_state=seed)
        for _, group in supported.groupby("label_key")
    ]
    sampled = pd.concat(parts)

    remaining_count = limit - len(sampled)
    if remaining_count > 0:
        remaining = supported.loc[~supported.index.isin(sampled.index)]
        if not remaining.empty:
            sampled = pd.concat(
                [
                    sampled,
                    remaining.sample(
                        min(remaining_count, len(remaining)),
                        random_state=seed,
                    ),
                ],
            )
    return sampled.head(limit).reset_index(drop=True)


def stable_price(label: str, image_id: str) -> int:
    variation = int(hashlib.sha256(image_id.encode()).hexdigest()[:2], 16) % 5
    return DEMO_PRICE[label] + variation * 5_000


def prepare_catalog(limit: int, seed: int) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    metadata_bytes = download_bytes(METADATA_URL)
    (SOURCE_DIR / "images.csv").write_bytes(metadata_bytes)
    (SOURCE_DIR / "LICENSE").write_bytes(download_bytes(LICENSE_URL))

    metadata = pd.read_csv(io.BytesIO(metadata_bytes))
    sampled = balanced_sample(metadata, limit=limit, seed=seed)

    rows: list[dict[str, object]] = []
    failures: list[str] = []
    counters: dict[str, int] = {}

    for _, item in sampled.iterrows():
        image_id = str(item["image"])
        label = str(item["label_key"])
        image_url = f"{REPOSITORY_RAW}/images/{image_id}.jpg"
        destination = IMAGE_DIR / f"{image_id}.jpg"

        try:
            if not destination.exists():
                image_bytes = download_bytes(image_url)
                with Image.open(io.BytesIO(image_bytes)) as image:
                    image.convert("RGB").save(destination, format="JPEG", quality=90)
        except Exception as error:
            failures.append(f"{image_id}: {error}")
            continue

        counters[label] = counters.get(label, 0) + 1
        category, korean_name, prompt = CATEGORY_INFO[label]
        kids = bool(item.get("kids", False))
        audience = "아동용 " if kids else ""
        name = f"{audience}{korean_name} {counters[label]:03d}"
        description = f"CC0 공개 데이터의 {audience}{korean_name} 이미지"

        rows.append(
            {
                "id": image_id,
                "name": name,
                "category": category,
                "description": description,
                "clip_prompt": f"{prompt}{' for kids' if kids else ''}",
                "price": stable_price(label, image_id),
                "image_path": f"cc0_clothing/images/{image_id}.jpg",
                "product_url": "",
                "source": "Clothing Dataset (CC0 1.0)",
            }
        )

    pd.DataFrame(rows).to_csv(CATALOG_PATH, index=False)
    EMBEDDINGS_PATH.unlink(missing_ok=True)
    print(f"catalog={CATALOG_PATH}")
    print(f"downloaded={len(rows)}")
    print(f"failed={len(failures)}")
    if failures:
        (DATA_DIR / "download_failures.txt").write_text(
            "\n".join(failures),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CC0 Clothing Dataset 표본과 Streamlit 카탈로그를 준비합니다."
    )
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_catalog(limit=args.limit, seed=args.seed)


if __name__ == "__main__":
    main()
