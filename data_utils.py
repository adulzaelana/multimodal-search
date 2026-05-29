"""
Data utilities for multimodal search.
Handles image loading, caching, and dataset management.
"""
import os
import json
import hashlib
import numpy as np
from PIL import Image
from tqdm import tqdm


def load_images_from_dir(
    directory: str,
    extensions: tuple = (".jpg", ".jpeg", ".png", ".webp", ".bmp"),
    recursive: bool = True,
    max_images: int | None = None,
) -> list[tuple[str, Image.Image]]:
    """Load all images from directory.

    Returns:
        List of (path, PIL.Image) tuples
    """
    import glob
    pattern = "**/*" if recursive else "*"
    paths = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(directory, pattern + ext), recursive=recursive))

    if max_images:
        paths = paths[:max_images]

    results = []
    for path in tqdm(paths, desc="Loading images"):
        try:
            img = Image.open(path).convert("RGB")
            results.append((path, img))
        except Exception as e:
            print(f"  Skipping {path}: {e}")

    return results


def cache_embeddings(
    embeddings: dict[str, np.ndarray],
    cache_path: str,
):
    """Cache embeddings to disk (NPZ format)."""
    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)
    paths = list(embeddings.keys())
    emb_array = np.array([embeddings[p] for p in paths])
    np.savez(cache_path, paths=paths, embeddings=emb_array)


def load_cached_embeddings(cache_path: str) -> dict[str, np.ndarray]:
    """Load cached embeddings from NPZ file."""
    data = np.load(cache_path, allow_pickle=True)
    paths = data["paths"]
    embeddings = data["embeddings"]
    return {str(p): embeddings[i] for i, p in enumerate(paths)}


def generate_captions_from_path(path: str) -> str:
    """Generate a simple caption from the image path/filename."""
    basename = os.path.splitext(os.path.basename(path))[0]
    # Replace separators with spaces
    caption = basename.replace("_", " ").replace("-", " ").replace(".", " ")
    # Remove numbers if too many
    words = [w for w in caption.split() if not w.isdigit() or len(w) < 4]
    return " ".join(words) if words else basename


def image_hash(img: Image.Image) -> str:
    """Compute perceptual hash for deduplication."""
    return hashlib.md5(img.tobytes()).hexdigest()


def deduplicate_images(images: list[tuple[str, Image.Image]]) -> list[tuple[str, Image.Image]]:
    """Remove duplicate images by content hash."""
    seen = set()
    results = []
    for path, img in images:
        h = image_hash(img)
        if h not in seen:
            seen.add(h)
            results.append((path, img))
    return results
