"""
FAISS vector index for similarity search.
Supports multiple index types (Flat, IVF, HNSW).
"""
import os
import numpy as np
import pickle


class FAISSIndex:
    """FAISS-based vector similarity index."""

    def __init__(self, dim: int, index_type: str = "flat"):
        self.dim = dim
        self.index_type = index_type
        self.index = None
        self.id_to_meta: dict[int, dict] = {}
        self._next_id = 0

    def build(self):
        import faiss
        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.dim)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.dim)
            n_centroids = int(min(4096, 4 * np.sqrt(self._next_id))) if self._next_id > 0 else 100
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, max(n_centroids, 1))
            self.index.nprobe = 10
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.dim, 32)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 64
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        if hasattr(self.index, "verbose") and faiss.get_num_gpus() > 0:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            except Exception:
                pass

    def add(self, embeddings: np.ndarray, metadata: list[dict] | None = None):
        """Add embeddings to index.

        Args:
            embeddings: (n, dim) array of normalized embeddings
            metadata: optional list of dicts with 'path', 'filename' etc.
        """
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        n = len(embeddings)
        ids = np.arange(self._next_id, self._next_id + n)

        if self.index is None:
            self.build()
            self.index.add(embeddings)
        elif self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(embeddings)
            self.index.add(embeddings)
        else:
            self.index.add(embeddings)

        if metadata:
            for i, meta in enumerate(metadata):
                self.id_to_meta[self._next_id + i] = meta

        self._next_id += n

    def search(self, query: np.ndarray, k: int = 10) -> tuple[list[float], list[dict]]:
        """Search index for top-K similar vectors.

        Returns:
            (scores, metadata_list)
        """
        if self.index is None or self.index.ntotal == 0:
            return [], []

        query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        distances, indices = self.index.search(query, k)

        scores = distances[0].tolist()
        results = []
        for idx in indices[0]:
            if idx >= 0:
                meta = self.id_to_meta.get(int(idx), {})
                results.append(meta)
            else:
                results.append({})

        return scores, results

    def save(self, path: str):
        """Save index and metadata to disk."""
        import faiss
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        if hasattr(self.index, "get_gpu_provider"):
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(cpu_index, path)
        else:
            faiss.write_index(self.index, path)

        meta_path = f"{path}.meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump({"id_to_meta": self.id_to_meta, "next_id": self._next_id}, f)

    def load(self, path: str):
        """Load index and metadata from disk."""
        import faiss
        self.index = faiss.read_index(path)
        self.dim = self.index.d

        meta_path = f"{path}.meta.pkl"
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                data = pickle.load(f)
                self.id_to_meta = data["id_to_meta"]
                self._next_id = data["next_id"]

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index else 0

    def get_stats(self) -> dict:
        return {
            "dimension": self.dim,
            "total_vectors": self.size,
            "index_type": self.index_type,
            "has_gpu": hasattr(self.index, "get_gpu_provider") if self.index else False,
        }
