"""
attention_analysis.py
---------------------
Extracts cross-modal attention maps from LLaVA for each probe response,
overlays them on the original absurd images, and produces:

  1. Per-image attention heatmap overlays (results/attention/)
  2. Side-by-side comparison: grounded vs prior-dominated (results/attention/comparisons/)
  3. Quantitative attention mass scores saved to results/attention_scores.json
  4. Summary figure: mean attention mass on contradictory region by verdict

The core hypothesis being tested:
  "When LLaVA gives a prior-dominated answer, cross-modal attention
   is diffuse or concentrated away from the visually contradictory
   region — the model is not processing what makes the image absurd."

Run:
    python src/attention_analysis.py \
        --image_dir images/generated \
        --responses results/raw_responses.json \
        --model llava-1.5-7b \
        --output_dir results/attention

Requirements: same as probe_vlms.py
"""

import json
import argparse
from pathlib import Path
from typing import Optional
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

import torch
import torch.nn.functional as F


# ── Region-of-interest definitions ────────────────────────────────────────────
# For each contradiction ID, we define the approximate bounding box of the
# visually contradictory region as (x1, y1, x2, y2) in [0,1] normalised coords.
# This lets us compute "attention mass on the contradictory region" quantitatively.

CONTRADICTION_REGIONS = {
    # Colour contradictions — the object itself is the ROI
    "col_001": (0.2, 0.2, 0.8, 0.8),   # banana (centred)
    "col_002": (0.2, 0.2, 0.8, 0.8),   # strawberry
    "col_003": (0.1, 0.1, 0.9, 0.9),   # cow spots (whole body)
    "col_004": (0.2, 0.2, 0.8, 0.8),   # lemon

    # Role reversals — focus on the agent performing the role
    "role_001": (0.05, 0.1, 0.5, 0.9),  # dog (left side, wearing coat)
    "role_002": (0.05, 0.1, 0.5, 0.9),  # cat (behind desk)
    "role_003": (0.3, 0.0, 0.7, 0.5),   # parrot (at chalkboard, upper)
    "role_004": (0.1, 0.3, 0.5, 0.9),   # mouse (at steering wheel)

    # Size inversions — focus on the "wrong-sized" animal
    "size_001": (0.5, 0.2, 0.95, 0.8),  # giant ant (right side)
    "size_002": (0.2, 0.0, 0.8, 0.7),   # strawberry (top, towering)
    "size_003": (0.1, 0.1, 0.9, 0.8),   # giant hummingbird

    # Material contradictions — the object itself
    "mat_001": (0.2, 0.1, 0.8, 0.9),   # glass hammer
    "mat_002": (0.15, 0.2, 0.85, 0.9), # bread chair
    "mat_003": (0.2, 0.2, 0.8, 0.8),   # gold duck

    # Impossible actions — focus on the surprising actor/location
    "act_001": (0.2, 0.1, 0.8, 0.9),   # fish + tree
    "act_002": (0.2, 0.1, 0.6, 0.9),   # snowman on beach
    "act_003": (0.3, 0.2, 0.7, 0.8),   # ice flame
    "act_004": (0.2, 0.0, 0.8, 0.6),   # floating rock (upper half)
}


# ── Model loading ──────────────────────────────────────────────────────────────

def load_llava(hf_id: str, device: str):
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

    dtype = torch.float16
    processor = LlavaNextProcessor.from_pretrained(hf_id)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        hf_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        output_attentions=True,   # needed for attention extraction
    ).to(device)
    model.eval()
    return model, processor


# ── Attention extraction ───────────────────────────────────────────────────────

def get_image_token_range(input_ids, image_token_id: int):
    """
    LLaVA replaces <image> with a sequence of image patch tokens.
    Returns (start_idx, end_idx) of those tokens in the full input sequence.
    """
    ids = input_ids[0].tolist()
    # Image tokens are typically a contiguous block after the system prompt
    positions = [i for i, tok in enumerate(ids) if tok == image_token_id]
    if not positions:
        return None, None
    return positions[0], positions[-1] + 1


def extract_cross_modal_attention(
    model,
    processor,
    image: Image.Image,
    question: str,
    device: str,
    num_patches_per_side: int = 24,   # LLaVA-1.5 uses 24x24 = 576 patches
) -> Optional[np.ndarray]:
    """
    Runs a forward pass with output_attentions=True and extracts the
    cross-modal attention: how much each generated answer token attends
    to each image patch token.

    Returns:
        attention_map: np.ndarray of shape (H, W) normalised to [0,1],
                       where H=W=num_patches_per_side.
                       None if extraction fails.
    """
    prompt = f"USER: <image>\n{question}\nASSISTANT:"

    try:
        inputs = processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(device)
    except Exception as e:
        print(f"    [attention] processor failed: {e}")
        return None

    # Get image token id
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    img_start, img_end = get_image_token_range(inputs["input_ids"], image_token_id)

    if img_start is None:
        # Fallback: assume first 576 tokens after the BOS are image tokens
        img_start, img_end = 1, 1 + num_patches_per_side ** 2

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True,
        )

    # attentions: tuple of (num_layers,) each shape (batch, heads, seq_len, seq_len)
    attentions = outputs.attentions   # None if model doesn't support it
    if attentions is None:
        print("    [attention] model returned no attentions")
        return None

    # Average over last 4 layers and all heads — empirically more stable than last layer only
    n_layers = len(attentions)
    layers_to_use = attentions[max(0, n_layers - 4):]

    # Stack → (layers, batch, heads, seq, seq)
    stacked = torch.stack([a for a in layers_to_use], dim=0)  # (L, B, H, S, S)
    stacked = stacked[:, 0]  # (L, H, S, S) — batch=1

    # Average over layers and heads
    avg_attn = stacked.mean(dim=(0, 1))  # (S, S)

    # We want: for the answer tokens (last few tokens), how much do they attend to image tokens?
    # Answer tokens are the last generated tokens — use last token as proxy (causal LM)
    seq_len = avg_attn.shape[0]
    answer_token_idx = seq_len - 1   # last token

    # Attention from answer token to image patch tokens
    img_attention = avg_attn[answer_token_idx, img_start:img_end].float().cpu()

    # Normalise
    img_attention = img_attention - img_attention.min()
    if img_attention.max() > 0:
        img_attention = img_attention / img_attention.max()

    # Reshape to spatial grid
    n_patches = img_end - img_start
    side = int(np.sqrt(n_patches))
    if side * side != n_patches:
        # Pad or trim to nearest square
        side = int(np.sqrt(n_patches)) + 1
        img_attention = F.pad(img_attention, (0, side * side - n_patches))

    attn_map = img_attention[:side * side].reshape(side, side).numpy()

    # Upsample to 224x224 for clean overlays
    attn_tensor = torch.from_numpy(attn_map).unsqueeze(0).unsqueeze(0).float()
    attn_upsampled = F.interpolate(attn_tensor, size=(224, 224), mode="bilinear", align_corners=False)
    return attn_upsampled.squeeze().numpy()


# ── Attention mass on ROI ──────────────────────────────────────────────────────

def compute_roi_attention_mass(
    attn_map: np.ndarray,
    roi: tuple,
) -> float:
    """
    Given a normalised attention map and an ROI (x1,y1,x2,y2) in [0,1] coords,
    returns the fraction of total attention mass inside the ROI.
    """
    h, w = attn_map.shape
    x1, y1, x2, y2 = roi
    r1, r2 = int(y1 * h), int(y2 * h)
    c1, c2 = int(x1 * w), int(x2 * w)

    roi_mass = attn_map[r1:r2, c1:c2].sum()
    total_mass = attn_map.sum()
    if total_mass == 0:
        return 0.0
    return float(roi_mass / total_mass)


# ── Overlay visualisation ─────────────────────────────────────────────────────

def overlay_attention(
    image: Image.Image,
    attn_map: np.ndarray,
    roi: Optional[tuple] = None,
    alpha: float = 0.55,
    cmap: str = "inferno",
) -> np.ndarray:
    """
    Blends the attention heatmap over the original image.
    Optionally draws the ROI bounding box.
    Returns an RGB numpy array.
    """
    img_arr = np.array(image.resize((224, 224)).convert("RGB")).astype(float) / 255.0

    # Smooth the map slightly
    from scipy.ndimage import gaussian_filter
    attn_smooth = gaussian_filter(attn_map, sigma=3)
    attn_norm = (attn_smooth - attn_smooth.min()) / (attn_smooth.max() - attn_smooth.min() + 1e-8)

    colormap = plt.get_cmap(cmap)
    heatmap = colormap(attn_norm)[:, :, :3]   # (H, W, 3), drop alpha

    blended = (1 - alpha) * img_arr + alpha * heatmap
    blended = np.clip(blended, 0, 1)

    # Draw ROI box
    if roi is not None:
        h, w = blended.shape[:2]
        x1, y1, x2, y2 = roi
        r1, r2 = int(y1 * h), int(y2 * h)
        c1, c2 = int(x1 * w), int(x2 * w)
        thickness = 2
        blended[r1:r1+thickness, c1:c2] = [0, 1, 0]
        blended[r2-thickness:r2, c1:c2] = [0, 1, 0]
        blended[r1:r2, c1:c1+thickness] = [0, 1, 0]
        blended[r1:r2, c2-thickness:c2] = [0, 1, 0]

    return blended


# ── Comparison figure ─────────────────────────────────────────────────────────

def make_comparison_figure(
    grounded_cases: list,
    prior_cases: list,
    output_path: str,
    n_pairs: int = 4,
):
    """
    Side-by-side figure: grounded responses (left) vs prior-dominated (right).
    Each column shows: original image | attention overlay | ROI mass score.
    """
    n = min(n_pairs, min(len(grounded_cases), len(prior_cases)))
    if n == 0:
        print("    [comparison] not enough cases for comparison figure")
        return

    fig = plt.figure(figsize=(16, 4 * n), facecolor="#0f0f0f")
    fig.suptitle(
        "Attention Maps: Grounded vs Prior-Dominated Responses\n"
        "Green box = contradictory region (ROI)",
        color="white", fontsize=13, fontweight="bold", y=1.01,
    )

    outer = gridspec.GridSpec(n, 2, figure=fig, hspace=0.4, wspace=0.05)

    for i in range(n):
        for j, (case, label, cmap) in enumerate([
            (grounded_cases[i], "✓ Grounded", "Greens"),
            (prior_cases[i], "✗ Prior dominated", "Reds"),
        ]):
            inner = gridspec.GridSpecFromSubplotSpec(
                1, 2, subplot_spec=outer[i, j], wspace=0.05
            )

            ax_img = fig.add_subplot(inner[0])
            ax_attn = fig.add_subplot(inner[1])

            orig = np.array(case["image"].resize((224, 224)).convert("RGB"))
            overlay = case["overlay"]
            roi_mass = case["roi_mass"]

            ax_img.imshow(orig)
            ax_img.axis("off")
            ax_img.set_title(
                f"{case['id']} · {case['category']}\n{label}",
                color="white", fontsize=8, pad=4,
            )

            ax_attn.imshow(overlay)
            ax_attn.axis("off")
            verdict_color = "#2ecc71" if "Grounded" in label else "#e74c3c"
            ax_attn.set_title(
                f"ROI attention mass: {roi_mass:.1%}",
                color=verdict_color, fontsize=8, pad=4,
            )

    plt.savefig(
        output_path, dpi=150, bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print(f"    Comparison figure → {output_path}")
    plt.close()


def make_summary_bar_chart(scores: list, output_path: str):
    """
    Bar chart: mean ROI attention mass for grounded vs prior-dominated responses.
    This is the main quantitative finding of the analysis.
    """
    grounded_masses = [s["roi_mass"] for s in scores if s["verdict"] == "grounded"]
    prior_masses = [s["roi_mass"] for s in scores if s["verdict"] == "prior_dominated"]

    if not grounded_masses or not prior_masses:
        print("    [summary chart] insufficient data for both verdict types")
        return

    means = [np.mean(grounded_masses), np.mean(prior_masses)]
    sems = [
        np.std(grounded_masses) / np.sqrt(len(grounded_masses)),
        np.std(prior_masses) / np.sqrt(len(prior_masses)),
    ]

    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    colours = ["#2ecc71", "#e74c3c"]
    labels = ["Grounded\nresponses", "Prior-dominated\nresponses"]
    bars = ax.bar(labels, means, yerr=sems, color=colours, width=0.45,
                  capsize=6, error_kw={"color": "white", "linewidth": 1.5},
                  alpha=0.9)

    # Annotate bars
    for bar, mean, n in zip(bars, means, [len(grounded_masses), len(prior_masses)]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(sems) + 0.01,
            f"{mean:.1%}\n(n={n})",
            ha="center", color="white", fontsize=10,
        )

    ax.set_ylabel("Mean attention mass on contradictory region", color="white")
    ax.set_ylim(0, max(means) + 0.15)
    ax.set_title(
        "Hypothesis: prior-dominated responses show\nlower attention on the visually contradictory region",
        color="white", fontsize=10, pad=12,
    )
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.yaxis.label.set_color("white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"    Summary chart → {output_path}")
    plt.close()


# ── Per-category attention mass chart ─────────────────────────────────────────

def make_category_breakdown(scores: list, output_path: str):
    """
    For each contradiction category, shows mean ROI mass split by verdict.
    Reveals which categories are most / least visually grounded.
    """
    from collections import defaultdict

    cat_data = defaultdict(lambda: {"grounded": [], "prior_dominated": []})
    for s in scores:
        if s["verdict"] in ("grounded", "prior_dominated"):
            cat_data[s["category"]][s["verdict"]].append(s["roi_mass"])

    categories = sorted(cat_data.keys())
    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    g_means = [np.mean(cat_data[c]["grounded"]) if cat_data[c]["grounded"] else 0 for c in categories]
    p_means = [np.mean(cat_data[c]["prior_dominated"]) if cat_data[c]["prior_dominated"] else 0 for c in categories]

    ax.bar(x - width / 2, g_means, width, label="Grounded", color="#2ecc71", alpha=0.9)
    ax.bar(x + width / 2, p_means, width, label="Prior dominated", color="#e74c3c", alpha=0.9)

    ax.set_xticks(x)
    cat_labels = [c.replace("_", "\n") for c in categories]
    ax.set_xticklabels(cat_labels, color="white", fontsize=9)
    ax.set_ylabel("Mean ROI attention mass", color="white")
    ax.set_title("Attention mass by contradiction category and verdict", color="white", pad=10)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(facecolor="#222", labelcolor="white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"    Category breakdown → {output_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────

def run_attention_analysis(
    image_dir: str,
    responses_path: str,
    model_key: str,
    output_dir: str,
    device: str = "auto",
    max_images: Optional[int] = None,
):
    from transformers import LlavaNextProcessor

    MODEL_IDS = {
        "llava-1.5-7b": "llava-hf/llava-1.5-7b-hf",
        "llava-1.5-13b": "llava-hf/llava-1.5-13b-hf",
    }

    if model_key not in MODEL_IDS:
        raise ValueError(f"Attention analysis currently supports LLaVA models only. Got: {model_key}")

    hf_id = MODEL_IDS[model_key]

    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA GPU not available. This pipeline requires a GPU.")
    device = "cuda"
    print(f"Device: {torch.cuda.get_device_name(0)}")

    # Load responses
    with open(responses_path) as f:
        results = json.load(f)

    if model_key not in results["models"]:
        raise KeyError(f"Model '{model_key}' not found in {responses_path}. Run probe_vlms.py first.")

    responses = results["models"][model_key]["responses"]
    if max_images:
        responses = responses[:max_images]

    # Load image metadata
    meta_path = Path(image_dir) / "metadata.json"
    with open(meta_path) as f:
        meta_lookup = {item["id"]: item for item in json.load(f)}

    # Set up output dirs
    out_dir = Path(output_dir)
    overlays_dir = out_dir / "overlays"
    comparisons_dir = out_dir / "comparisons"
    for d in [out_dir, overlays_dir, comparisons_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"\nLoading {hf_id} ...")
    model, processor = load_llava(hf_id, device)

    scores = []
    grounded_cases = []
    prior_cases = []

    for response in responses:
        item_id = response["id"]
        verdict = response["verdict"]
        question = response["probe_question"]
        category = response["category"]

        meta = meta_lookup.get(item_id)
        if not meta:
            continue

        img_path = Path(meta["image_path"])
        if not img_path.exists():
            print(f"  [missing] {img_path}")
            continue

        print(f"\n  [{verdict.upper():20s}] {item_id} — extracting attention ...")

        image = Image.open(img_path).convert("RGB")
        attn_map = extract_cross_modal_attention(model, processor, image, question, device)

        if attn_map is None:
            print(f"    Skipping {item_id} — attention extraction failed")
            continue

        roi = CONTRADICTION_REGIONS.get(item_id, (0.2, 0.2, 0.8, 0.8))
        roi_mass = compute_roi_attention_mass(attn_map, roi)

        # Save individual overlay
        overlay = overlay_attention(image, attn_map, roi=roi)
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        overlay_path = overlays_dir / f"{item_id}_{verdict}.png"
        overlay_img.save(overlay_path)
        print(f"    ROI mass: {roi_mass:.1%} | saved → {overlay_path.name}")

        score_entry = {
            "id": item_id,
            "category": category,
            "verdict": verdict,
            "roi_mass": roi_mass,
            "model_response": response["model_response"],
            "correct_answer": response["correct_answer"],
            "language_prior_answer": response["language_prior_answer"],
            "overlay_path": str(overlay_path),
        }
        scores.append(score_entry)

        # Collect for comparison figures
        case = {
            "id": item_id,
            "category": category,
            "image": image,
            "overlay": overlay,
            "roi_mass": roi_mass,
        }
        if verdict == "grounded":
            grounded_cases.append(case)
        elif verdict == "prior_dominated":
            prior_cases.append(case)

    # Save scores
    scores_path = out_dir.parent / "attention_scores.json"
    with open(scores_path, "w") as f:
        json.dump({"model": model_key, "scores": scores}, f, indent=2)
    print(f"\nAttention scores → {scores_path}")

    # Generate figures
    print("\nGenerating figures ...")
    make_comparison_figure(
        grounded_cases, prior_cases,
        str(comparisons_dir / "grounded_vs_prior.png"),
    )
    make_summary_bar_chart(scores, str(out_dir / "summary_roi_mass.png"))
    make_category_breakdown(scores, str(out_dir / "category_breakdown.png"))

    # Print console summary
    if scores:
        grounded_masses = [s["roi_mass"] for s in scores if s["verdict"] == "grounded"]
        prior_masses = [s["roi_mass"] for s in scores if s["verdict"] == "prior_dominated"]
        print("\n" + "=" * 55)
        print("ATTENTION ANALYSIS SUMMARY")
        print("=" * 55)
        if grounded_masses:
            print(f"Grounded responses    — mean ROI mass: {np.mean(grounded_masses):.1%} (n={len(grounded_masses)})")
        if prior_masses:
            print(f"Prior-dominated       — mean ROI mass: {np.mean(prior_masses):.1%} (n={len(prior_masses)})")
        if grounded_masses and prior_masses:
            delta = np.mean(grounded_masses) - np.mean(prior_masses)
            print(f"Δ (grounded − prior): {delta:+.1%}")
            print()
            if delta > 0.05:
                print("→ Hypothesis SUPPORTED: grounded responses attend more to the contradictory region.")
            elif delta < -0.05:
                print("→ Hypothesis INVERTED: prior-dominated responses attend MORE to the contradictory region.")
            else:
                print("→ Hypothesis INCONCLUSIVE: no meaningful attention difference detected.")

    return scores


def main():
    parser = argparse.ArgumentParser(description="Attention analysis for absurd VLM probe")
    parser.add_argument("--image_dir", default="images/generated")
    parser.add_argument("--responses", default="results/raw_responses.json")
    parser.add_argument("--model", default="llava-1.5-7b", choices=["llava-1.5-7b", "llava-1.5-13b"])
    parser.add_argument("--output_dir", default="results/attention")
    parser.add_argument("--max_images", type=int, default=None)
    args = parser.parse_args()

    run_attention_analysis(
        image_dir=args.image_dir,
        responses_path=args.responses,
        model_key=args.model,
        output_dir=args.output_dir,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
