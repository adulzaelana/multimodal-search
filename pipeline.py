"""
End-to-end multimodal search pipeline.
Index images, search by text or image, and display results.
"""
import os
import argparse
import glob
from PIL import Image
import numpy as np
from tqdm import tqdm


class SearchPipeline:
    """CLIP + FAISS search pipeline."""

    def __init__(
        self,
        encoder_model: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        index_type: str = "flat",
        device: str | None = None,
    ):
        from clip_encoder import CLIPEncoder
        from faiss_index import FAISSIndex

        self.encoder = CLIPEncoder(
            model_name=encoder_model,
            pretrained=pretrained,
            device=device,
        )
        self.index = FAISSIndex(dim=self.encoder.embed_dim, index_type=index_type)
        self.cached_embeddings: dict[str, np.ndarray] = {}

    def index_directory(
        self,
        image_dir: str,
        extensions: tuple = (".jpg", ".jpeg", ".png", ".webp"),
        recursive: bool = True,
        cache_embeddings: bool = True,
        batch_size: int = 32,
    ) -> int:
        """Index all images in a directory."""
        pattern = "**/*" if recursive else "*"
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(image_dir, pattern + ext), recursive=recursive))

        if not image_paths:
            print(f"No images found in {image_dir}")
            return 0

        print(f"Found {len(image_paths)} images. Encoding...")
        images = []
        valid_paths = []
        for path in tqdm(image_paths):
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_paths.append(path)
            except Exception as e:
                print(f"  Skipping {path}: {e}")

        # Batch encode
        all_embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            embs = self.encoder.encode_images(batch)
            all_embeddings.append(embs)

        if all_embeddings:
            all_embeddings = np.vstack(all_embeddings)
            metadata = [{"path": p, "filename": os.path.basename(p)} for p in valid_paths]
            self.index.add(all_embeddings, metadata)

            if cache_embeddings:
                for path, emb in zip(valid_paths, all_embeddings):
                    self.cached_embeddings[path] = emb

        print(f"Indexed {self.index.size} images")
        return self.index.size

    def text_search(self, query: str, k: int = 10) -> list[dict]:
        """Search by text description."""
        text_emb = self.encoder.encode_text(query)
        scores, results = self.index.search(text_emb, k)
        return self._format_results(scores, results)

    def image_search(self, image_path: str, k: int = 10) -> list[dict]:
        """Search by image similarity."""
        img = Image.open(image_path).convert("RGB")
        image_emb = self.encoder.encode_image(img)
        scores, results = self.index.search(image_emb, k)
        return self._format_results(scores, results)

    def hybrid_search(
        self,
        text_query: str | None = None,
        image_path: str | None = None,
        k: int = 10,
        alpha: float = 0.5,
    ) -> list[dict]:
        """Hybrid text + image search with weighted combination."""
        if text_query and image_path:
            text_emb = self.encoder.encode_text(text_query)
            img = Image.open(image_path).convert("RGB")
            image_emb = self.encoder.encode_image(img)
            combined = alpha * text_emb + (1 - alpha) * image_emb
            combined = combined / np.linalg.norm(combined)
            scores, results = self.index.search(combined, k)
            return self._format_results(scores, results)
        elif text_query:
            return self.text_search(text_query, k)
        elif image_path:
            return self.image_search(image_path, k)
        else:
            return []

    def _format_results(self, scores: list[float], metadata: list[dict]) -> list[dict]:
        return [
            {"score": s, "path": m.get("path", ""), "filename": m.get("filename", "")}
            for s, m in zip(scores, metadata)
            if m.get("path")
        ]

    def save(self, index_path: str):
        self.index.save(index_path)

    def load(self, index_path: str):
        self.index.load(index_path)

    def get_stats(self) -> dict:
        stats = self.index.get_stats()
        stats["model"] = self.encoder.model_name
        stats["cached_embeddings"] = len(self.cached_embeddings)
        return stats


def main():
    parser = argparse.ArgumentParser(description="Multimodal Search Pipeline")
    parser.add_argument("--index", type=str, help="Index directory path")
    parser.add_argument("--output", type=str, default="search_index.faiss", help="Index output file")
    parser.add_argument("--search", type=str, help="Text query for search")
    parser.add_argument("--image", type=str, help="Image path for image search")
    parser.add_argument("--k", type=int, default=10, help="Number of results")
    parser.add_argument("--model", type=str, default="ViT-B-32", help="CLIP model")
    parser.add_argument("--load", type=str, help="Load existing index")
    parser.add_argument("--stats", action="store_true", help="Show index stats")
    args = parser.parse_args()

    pipeline = SearchPipeline(encoder_model=args.model)

    if args.load:
        print(f"Loading index from {args.load}")
        pipeline.load(args.load)
    elif args.index:
        pipeline.index_directory(args.index)
        pipeline.save(args.output)
        print(f"Index saved to {args.output}")

    if args.stats or not (args.search or args.index or args.load):
        stats = pipeline.get_stats()
        print(f"\nIndex Stats:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        return

    if args.search:
        print(f"\nSearching for: \"{args.search}\"")
        results = pipeline.text_search(args.search, args.k)
        for i, r in enumerate(results):
            print(f"  {i+1}. {r['filename']} (score: {r['score']:.4f})")

    if args.image:
        print(f"\nSearching by image: {args.image}")
        results = pipeline.image_search(args.image, args.k)
        for i, r in enumerate(results):
            print(f"  {i+1}. {r['filename']} (score: {r['score']:.4f})")


if __name__ == "__main__":
    main()
