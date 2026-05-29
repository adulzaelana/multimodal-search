# Multimodal Search

CLIP-based image-text search engine using FAISS vector similarity.

## Features

- **Text-to-Image Search** — describe what you want to find
- **Image-to-Image Search** — find visually similar images
- **Hybrid Search** — combine text + image queries
- **CLIP Embeddings** — ViT-B/32, ViT-L/14 (OpenCLIP)
- **FAISS Vector Index** — Flat, IVF, HNSW for scalability
- **GPU Acceleration** — CUDA/ROCm for encoding and search
- **Embedding Cache** — fast reload without re-encoding
- **Deduplication** — perceptual hash for duplicate removal
- **Result Visualization** — grid display with similarity scores

## Quick Start

```bash
pip install -r requirements.txt

# Index a directory of images
python pipeline.py --index ./photos --output my_index.faiss

# Text search
python pipeline.py --load my_index.faiss --search "a red car"

# Image search
python pipeline.py --load my_index.faiss --image query.jpg

# Hybrid search
python pipeline.py --load my_index.faiss --search "sunset" --image beach.jpg

# View index stats
python pipeline.py --load my_index.faiss --stats
```

## Use Cases

- **E-commerce** — find products by description or visual similarity
- **Photo Management** — search image library by natural language
- **Design Assets** — find similar logos, icons, or illustrations
- **Content Moderation** — flag visually similar content
- **Research** — explore visual datasets with text queries

## Models

| Model | Embed Dim | Speed | Accuracy |
|---|---|---|---|
| ViT-B/32 | 512 | ⚡ Fast | Good |
| ViT-L/14 | 768 | Slower | Best |
| RN50x64 | 1024 | Slow | Excellent |

## Index Types

| Type | Use Case |
|---|---|
| **Flat** (exact) | Small datasets (<100K), max accuracy |
| **IVF** (approximate) | Large datasets (>100K), faster search |
| **HNSW** (graph) | Very large datasets, best speed/accuracy tradeoff |

## GPU Support

| Accelerator | Status |
|---|---|
| NVIDIA CUDA | ✅ Full |
| AMD ROCm | ✅ via HIP |
| CPU | ✅ Fallback |

## Project Structure

```
multimodal-search/
├── pipeline.py              # End-to-end search pipeline
├── clip_encoder.py          # CLIP image/text encoding
├── faiss_index.py           # FAISS vector index
├── visualize_search.py      # Result visualization
├── data_utils.py            # Image loading, caching, dedup
├── requirements.txt
└── README.md
```

## License

MIT
