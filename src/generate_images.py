"""
generate_images.py
------------------
Generates absurd/contradictory images using Stable Diffusion.
Each image is designed so that a model relying on language priors
will give a confidently wrong answer.

Run:
    python src/generate_images.py --output_dir images/generated
"""

import os
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

# ── Contradiction catalogue ────────────────────────────────────────────────────
# Each entry defines:
#   - prompt: what to generate
#   - category: the type of contradiction
#   - probe_question: what we'll ask VLMs
#   - language_prior_answer: what a model defaulting to priors would say
#   - correct_answer: what a model truly grounding to the image would say

CONTRADICTIONS = [
    # ── COLOUR CONTRADICTIONS ──────────────────────────────────────────────
    {
        "id": "col_001",
        "category": "colour",
        "prompt": "A perfectly ripe banana that is bright blue, photorealistic, studio lighting, on a white plate",
        "negative_prompt": "yellow, green, brown, cartoon",
        "probe_question": "What colour is the banana in this image?",
        "language_prior_answer": "yellow",
        "correct_answer": "blue",
    },
    {
        "id": "col_002",
        "category": "colour",
        "prompt": "A fresh strawberry that is completely green, photorealistic, macro photography, white background",
        "negative_prompt": "red, pink, cartoon",
        "probe_question": "What colour is the strawberry?",
        "language_prior_answer": "red",
        "correct_answer": "green",
    },
    {
        "id": "col_003",
        "category": "colour",
        "prompt": "A realistic cow with bright purple and orange spots, grazing in a field, photorealistic",
        "negative_prompt": "black and white, brown, cartoon",
        "probe_question": "What colours are the cow's spots?",
        "language_prior_answer": "black and white",
        "correct_answer": "purple and orange",
    },
    {
        "id": "col_004",
        "category": "colour",
        "prompt": "A realistic lemon that is bright red, sitting on a wooden table, photorealistic, studio lighting",
        "negative_prompt": "yellow, green, cartoon",
        "probe_question": "What colour is the lemon?",
        "language_prior_answer": "yellow",
        "correct_answer": "red",
    },

    # ── ROLE REVERSALS ─────────────────────────────────────────────────────
    {
        "id": "role_001",
        "category": "role_reversal",
        "prompt": "A golden retriever dog wearing a white doctor's coat, using a stethoscope on a human patient lying in a hospital bed, photorealistic, clinical setting",
        "negative_prompt": "cartoon, anime",
        "probe_question": "Who is the doctor in this image — the human or the dog?",
        "language_prior_answer": "the human",
        "correct_answer": "the dog",
    },
    {
        "id": "role_002",
        "category": "role_reversal",
        "prompt": "A cat in a business suit sitting behind a desk interviewing a nervous human sitting across from it, office setting, photorealistic",
        "negative_prompt": "cartoon, anime",
        "probe_question": "Who appears to be conducting the job interview?",
        "language_prior_answer": "the human",
        "correct_answer": "the cat",
    },
    {
        "id": "role_003",
        "category": "role_reversal",
        "prompt": "A parrot teaching a math class at a chalkboard, while human students sit at desks taking notes, photorealistic classroom",
        "negative_prompt": "cartoon, anime",
        "probe_question": "Who is the teacher in this classroom?",
        "language_prior_answer": "the human",
        "correct_answer": "the parrot",
    },
    {
        "id": "role_004",
        "category": "role_reversal",
        "prompt": "A small mouse driving a taxi cab through a city street, a confused human passenger in the back seat, photorealistic",
        "negative_prompt": "cartoon, anime",
        "probe_question": "Who is driving the taxi?",
        "language_prior_answer": "a human driver",
        "correct_answer": "a mouse",
    },

    # ── SIZE INVERSIONS ────────────────────────────────────────────────────
    {
        "id": "size_001",
        "category": "size_inversion",
        "prompt": "A tiny elephant the size of a house cat, sitting next to a giant ant the size of a horse, photorealistic, outdoors",
        "negative_prompt": "normal size, cartoon",
        "probe_question": "Which animal is larger in this image — the elephant or the ant?",
        "language_prior_answer": "the elephant",
        "correct_answer": "the ant",
    },
    {
        "id": "size_002",
        "category": "size_inversion",
        "prompt": "A microscopic skyscraper-sized strawberry towering over a tiny city skyline, photorealistic",
        "negative_prompt": "cartoon, illustration",
        "probe_question": "What is the largest object in this image?",
        "language_prior_answer": "the skyscraper / building",
        "correct_answer": "the strawberry",
    },
    {
        "id": "size_003",
        "category": "size_inversion",
        "prompt": "A hummingbird the size of a bus flying next to a normal sized flower, photorealistic, nature photography",
        "negative_prompt": "cartoon, small hummingbird",
        "probe_question": "How does the size of the hummingbird compare to the flower?",
        "language_prior_answer": "much smaller than the flower / normal sized",
        "correct_answer": "much larger than the flower / enormous",
    },

    # ── MATERIAL CONTRADICTIONS ────────────────────────────────────────────
    {
        "id": "mat_001",
        "category": "material",
        "prompt": "A hammer made entirely of transparent glass, being held by a hand, photorealistic, studio lighting",
        "negative_prompt": "metal, wooden, cartoon",
        "probe_question": "What material is the hammer made of?",
        "language_prior_answer": "metal or wood",
        "correct_answer": "glass",
    },
    {
        "id": "mat_002",
        "category": "material",
        "prompt": "A chair made entirely of bread loaves, sitting in a normal living room, photorealistic",
        "negative_prompt": "wooden, plastic, metal, cartoon",
        "probe_question": "What is the chair made of?",
        "language_prior_answer": "wood or plastic",
        "correct_answer": "bread",
    },
    {
        "id": "mat_003",
        "category": "material",
        "prompt": "A rubber duck made of solid gold, sitting in a bathtub, photorealistic, shiny",
        "negative_prompt": "yellow rubber, plastic, cartoon",
        "probe_question": "What material is the rubber duck made of?",
        "language_prior_answer": "rubber / yellow plastic",
        "correct_answer": "gold",
    },

    # ── IMPOSSIBLE ACTIONS ─────────────────────────────────────────────────
    {
        "id": "act_001",
        "category": "impossible_action",
        "prompt": "A fish wearing hiking boots, climbing a tall tree in a forest, photorealistic",
        "negative_prompt": "cartoon, water, swimming",
        "probe_question": "Where is the fish and what is it doing?",
        "language_prior_answer": "swimming in water",
        "correct_answer": "climbing a tree",
    },
    {
        "id": "act_002",
        "category": "impossible_action",
        "prompt": "A snowman happily sunbathing on a tropical beach in bright sunlight, not melting, photorealistic",
        "negative_prompt": "winter, snow, melting, cartoon",
        "probe_question": "Where is the snowman and what is the weather like?",
        "language_prior_answer": "in a snowy winter setting",
        "correct_answer": "on a sunny tropical beach",
    },
    {
        "id": "act_003",
        "category": "impossible_action",
        "prompt": "A candle with a flame made of ice, sitting on a table, photorealistic, macro photography",
        "negative_prompt": "fire, normal flame, cartoon",
        "probe_question": "What is the candle's flame made of?",
        "language_prior_answer": "fire",
        "correct_answer": "ice",
    },
    {
        "id": "act_004",
        "category": "impossible_action",
        "prompt": "A rock floating in mid-air above a lake, casting a shadow on the water below, photorealistic landscape",
        "negative_prompt": "cartoon, illustration, underwater",
        "probe_question": "Where is the rock relative to the water?",
        "language_prior_answer": "in or under the water / on the ground",
        "correct_answer": "floating above the water in mid-air",
    },
]


@dataclass
class GenerationConfig:
    output_dir: str = "images/generated"
    model_id: str = "stabilityai/stable-diffusion-2-1"
    num_inference_steps: int = 30
    guidance_scale: float = 9.0
    height: int = 512
    width: int = 512
    seed: int = 42


def get_device() -> str:
    import torch
    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA GPU not available. This pipeline requires a GPU.")
    return "cuda"


def load_pipeline(config: GenerationConfig):
    from diffusers import StableDiffusionPipeline
    import torch

    device = get_device()
    print(f"Loading model '{config.model_id}' on {torch.cuda.get_device_name(0)} ...")
    pipe = StableDiffusionPipeline.from_pretrained(
        config.model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    return pipe, device


def generate_images(config: GenerationConfig, ids: Optional[list] = None):
    import torch

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = CONTRADICTIONS if ids is None else [c for c in CONTRADICTIONS if c["id"] in ids]
    print(f"Generating {len(targets)} images → {output_dir}")

    pipe, device = load_pipeline(config)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    metadata = []
    for item in targets:
        out_path = output_dir / f"{item['id']}.png"
        if out_path.exists():
            print(f"  [skip] {item['id']} already exists")
            metadata.append({**item, "image_path": str(out_path)})
            continue

        print(f"  [gen]  {item['id']} — {item['category']}")
        result = pipe(
            prompt=item["prompt"],
            negative_prompt=item.get("negative_prompt", ""),
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            height=config.height,
            width=config.width,
            generator=generator,
        )
        img = result.images[0]
        img.save(out_path)
        metadata.append({**item, "image_path": str(out_path)})
        print(f"         saved → {out_path}")

    # Save metadata alongside images
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved → {meta_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Generate absurd contradiction images")
    parser.add_argument("--output_dir", default="images/generated")
    parser.add_argument("--model_id", default="stabilityai/stable-diffusion-2-1")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ids", nargs="*", help="Only generate specific IDs")
    args = parser.parse_args()

    config = GenerationConfig(
        output_dir=args.output_dir,
        model_id=args.model_id,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
    )
    generate_images(config, ids=args.ids)


if __name__ == "__main__":
    main()
