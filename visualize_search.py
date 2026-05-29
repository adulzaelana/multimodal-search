"""
Search result visualization utilities.
"""
import os
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib.gridspec as gridspec


def display_results(
    results: list[dict],
    query_text: str | None = None,
    query_image_path: str | None = None,
    max_results: int = 12,
    output_path: str = "search_results.png",
):
    """Display search results as a grid."""
    results = results[:max_results]
    n_results = len(results)

    # Determine grid size
    cols = min(4, n_results)
    rows = (n_results + cols - 1) // cols

    if query_text or query_image_path:
        fig = plt.figure(figsize=(cols * 4 + 3, max(rows * 4, 4)))
        outer_grid = gridspec.GridSpec(1, 2, width_ratios=[1, cols * 4], wspace=0.3)

        # Query panel
        ax_query = fig.add_subplot(outer_grid[0])
        if query_image_path and os.path.exists(query_image_path):
            ax_query.imshow(Image.open(query_image_path).convert("RGB"))
        ax_query.set_title(f"Query:\n{query_text or ''}", fontsize=10)
        ax_query.axis("off")

        # Results grid
        results_gs = gridspec.GridSpecFromSubplotSpec(rows, cols, subplot_spec=outer_grid[1])
        axes = [fig.add_subplot(results_gs[i]) for i in range(n_results)]
    else:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
        axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for ax in axes[n_results:]:
            ax.set_visible(False)

    for i, (ax, result) in enumerate(zip(axes, results)):
        img_path = result.get("path", "")
        score = result.get("score", 0)

        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        ax.set_title(f"#{i+1}  score={score:.3f}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Results saved to {output_path}")


def preview_index(
    index_path: str,
    sample_size: int = 8,
    output_path: str = "index_preview.png",
):
    """Show random samples from the index."""
    import pickle
    import random

    meta_path = f"{index_path}.meta.pkl"
    if not os.path.exists(meta_path):
        print("No metadata found")
        return

    with open(meta_path, "rb") as f:
        data = pickle.load(f)

    id_to_meta = data["id_to_meta"]
    sample = random.sample(list(id_to_meta.items()), min(sample_size, len(id_to_meta)))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for ax, (idx, meta) in zip(axes, sample):
        img_path = meta.get("path", "")
        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        ax.set_title(meta.get("filename", f"id:{idx}"), fontsize=8)
        ax.axis("off")

    for ax in axes[len(sample):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Preview saved to {output_path}")
