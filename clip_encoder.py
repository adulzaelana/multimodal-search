"""CLIP encoder for image and text embedding generation."""
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np


class CLIPEncoder:
    """Encode images and text using CLIP model."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.pretrained = pretrained

        try:
            import open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained, device=self.device
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
        except ImportError:
            import clip
            self.model, self.preprocess = clip.load(model_name, device=self.device)
            self.tokenizer = None

        self.model.eval()
        self.embed_dim = self.model.visual.output_dim if hasattr(self.model.visual, 'output_dim') else 512

    @torch.no_grad()
    def encode_image(self, image: Image.Image | np.ndarray) -> np.ndarray:
        """Encode a single image to embedding vector."""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        processed = self.preprocess(image).unsqueeze(0).to(self.device)
        features = self.model.encode_image(processed)
        features = F.normalize(features, dim=-1)
        return features.cpu().numpy().flatten()

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Encode a batch of images."""
        all_features = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            processed = torch.stack([self.preprocess(img) for img in batch]).to(self.device)
            features = self.model.encode_image(processed)
            features = F.normalize(features, dim=-1)
            all_features.append(features.cpu().numpy())
        return np.vstack(all_features)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text query to embedding vector."""
        if self.tokenizer:
            tokens = self.tokenizer([text]).to(self.device)
        else:
            import clip
            tokens = clip.tokenize([text]).to(self.device)
        features = self.model.encode_text(tokens)
        features = F.normalize(features, dim=-1)
        return features.cpu().numpy().flatten()

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode multiple text queries."""
        if self.tokenizer:
            tokens = self.tokenizer(texts).to(self.device)
        else:
            import clip
            tokens = clip.tokenize(texts).to(self.device)
        features = self.model.encode_text(tokens)
        features = F.normalize(features, dim=-1)
        return features.cpu().numpy()

    def similarity(self, image_emb: np.ndarray, text_emb: np.ndarray) -> float:
        """Compute cosine similarity between image and text embeddings."""
        return float(np.dot(image_emb, text_emb))
