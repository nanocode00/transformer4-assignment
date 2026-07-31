from __future__ import annotations

import argparse
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_DIR / "streamlit_app"
CATALOG_PATH = APP_DIR / "catalog.csv"
OUTPUT_PATH = APP_DIR / "catalog_embeddings.npz"
MODEL_NAME = "ViT-B/16"


def build_embeddings(batch_size: int) -> None:
    catalog = pd.read_csv(CATALOG_PATH, keep_default_na=False)
    image_paths = [(APP_DIR / value).resolve() for value in catalog["image_path"]]
    prompts = catalog["clip_prompt"].tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()

    image_vectors: list[np.ndarray] = []
    text_vectors: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            tensors = []
            for path in image_paths[start : start + batch_size]:
                with Image.open(path) as image:
                    tensors.append(preprocess(image.convert("RGB")))
            features = model.encode_image(torch.stack(tensors).to(device))
            features /= features.norm(dim=-1, keepdim=True)
            image_vectors.append(features.cpu().float().numpy())

        for start in range(0, len(prompts), batch_size):
            tokens = clip.tokenize(
                prompts[start : start + batch_size],
                truncate=True,
            ).to(device)
            features = model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)
            text_vectors.append(features.cpu().float().numpy())

    combined = np.concatenate(image_vectors) + np.concatenate(text_vectors)
    combined /= np.linalg.norm(combined, axis=1, keepdims=True)
    np.savez_compressed(
        OUTPUT_PATH,
        ids=np.asarray(catalog["id"].astype(str).tolist(), dtype=np.str_),
        embeddings=combined.astype(np.float32),
        model=np.asarray(MODEL_NAME, dtype=np.str_),
    )
    print(f"output={OUTPUT_PATH}")
    print(f"shape={combined.shape}")
    print(f"device={device}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CLIP 상품 임베딩을 미리 계산합니다.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    build_embeddings(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
