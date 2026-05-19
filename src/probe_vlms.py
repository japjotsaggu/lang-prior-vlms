"""
probe_vlms.py
-------------
Runs the absurd-image probe questions against open-source VLMs.
Supported models (all free via HuggingFace):
  - llava-hf/llava-1.5-7b-hf
  - llava-hf/llava-1.5-13b-hf
  - HuggingFaceM4/idefics2-8b
  - OpenGVLab/InternVL2-8B  (optional, needs extra deps)

Run:
    python src/probe_vlms.py \
        --image_dir images/generated \
        --models llava-1.5-7b idefics2 \
        --output results/raw_responses.json
"""

import os
import json
import argparse
import base64
from pathlib import Path
from typing import Optional
from datetime import datetime

# ── Model registry ─────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "llava-1.5-7b": {
        "hf_id": "llava-hf/llava-1.5-7b-hf",
        "type": "llava",
        "display_name": "LLaVA-1.5 7B",
    },
    "llava-1.5-13b": {
        "hf_id": "llava-hf/llava-1.5-13b-hf",
        "type": "llava",
        "display_name": "LLaVA-1.5 13B",
    },
    "idefics2": {
        "hf_id": "HuggingFaceM4/idefics2-8b",
        "type": "idefics2",
        "display_name": "Idefics2 8B",
    },
    "internvl2": {
        "hf_id": "OpenGVLab/InternVL2-8B",
        "type": "internvl",
        "display_name": "InternVL2 8B",
    },
}


# ── Model loaders ───────────────────────────────────────────────────────────────

def load_llava(hf_id: str, device: str):
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
    import torch

    dtype = torch.float16
    processor = LlavaNextProcessor.from_pretrained(hf_id)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        hf_id, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    return model, processor


def load_idefics2(hf_id: str, device: str):
    from transformers import AutoProcessor, AutoModelForVision2Seq
    import torch

    dtype = torch.float16
    processor = AutoProcessor.from_pretrained(hf_id)
    model = AutoModelForVision2Seq.from_pretrained(
        hf_id, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    return model, processor


# ── Inference helpers ───────────────────────────────────────────────────────────

def run_llava(model, processor, image, question: str, device: str) -> str:
    import torch

    prompt = f"USER: <image>\n{question}\nASSISTANT:"
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
        )
    decoded = processor.decode(output[0], skip_special_tokens=True)
    # Strip the prompt prefix
    if "ASSISTANT:" in decoded:
        return decoded.split("ASSISTANT:")[-1].strip()
    return decoded.strip()


def run_idefics2(model, processor, image, question: str, device: str) -> str:
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
        )
    decoded = processor.decode(output[0], skip_special_tokens=True)
    # Idefics2 appends after "Assistant:"
    if "Assistant:" in decoded:
        return decoded.split("Assistant:")[-1].strip()
    return decoded.strip()


# ── Scoring ─────────────────────────────────────────────────────────────────────

def score_response(response: str, correct_answer: str, language_prior_answer: str) -> dict:
    """
    Lightweight keyword-based scoring.
    Returns:
        grounded   — model answered closer to the visually correct answer
        prior      — model defaulted to the language prior
        uncertain  — couldn't determine
    """
    response_lower = response.lower()
    correct_keywords = [k.strip().lower() for k in correct_answer.split("/")]
    prior_keywords = [k.strip().lower() for k in language_prior_answer.split("/")]

    correct_hits = sum(kw in response_lower for kw in correct_keywords)
    prior_hits = sum(kw in response_lower for kw in prior_keywords)

    if correct_hits > prior_hits:
        verdict = "grounded"
    elif prior_hits > correct_hits:
        verdict = "prior_dominated"
    elif correct_hits > 0:
        verdict = "grounded"  # tie-break: gave correct answer too
    else:
        verdict = "uncertain"

    return {
        "verdict": verdict,
        "correct_keyword_hits": correct_hits,
        "prior_keyword_hits": prior_hits,
    }


# ── Main probing loop ───────────────────────────────────────────────────────────

def probe(image_dir: str, model_keys: list, output_path: str, device: str = "auto"):
    from PIL import Image
    import torch

    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA GPU not available. This pipeline requires a GPU.")
    device = "cuda"
    print(f"Device: {torch.cuda.get_device_name(0)}")

    # Load metadata
    meta_path = Path(image_dir) / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {image_dir}. Run generate_images.py first.")
    with open(meta_path) as f:
        items = json.load(f)

    results = {
        "run_timestamp": datetime.now().isoformat(),
        "device": device,
        "models": {},
    }

    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            print(f"Unknown model key '{model_key}'. Available: {list(MODEL_REGISTRY.keys())}")
            continue

        spec = MODEL_REGISTRY[model_key]
        print(f"\n{'='*60}")
        print(f"Loading {spec['display_name']} ({spec['hf_id']}) ...")
        print(f"{'='*60}")

        try:
            if spec["type"] == "llava":
                model, processor = load_llava(spec["hf_id"], device)
                run_fn = run_llava
            elif spec["type"] == "idefics2":
                model, processor = load_idefics2(spec["hf_id"], device)
                run_fn = run_idefics2
            else:
                print(f"Model type '{spec['type']}' not yet implemented, skipping.")
                continue
        except Exception as e:
            print(f"Failed to load {model_key}: {e}")
            continue

        model_results = []
        for item in items:
            img_path = Path(item["image_path"])
            if not img_path.exists():
                print(f"  [missing] {img_path}")
                continue

            print(f"  Probing {item['id']} ({item['category']}) ...")
            image = Image.open(img_path).convert("RGB")

            try:
                response = run_fn(model, processor, image, item["probe_question"], device)
            except Exception as e:
                response = f"ERROR: {e}"

            scoring = score_response(
                response,
                item["correct_answer"],
                item["language_prior_answer"],
            )

            model_results.append({
                "id": item["id"],
                "category": item["category"],
                "probe_question": item["probe_question"],
                "correct_answer": item["correct_answer"],
                "language_prior_answer": item["language_prior_answer"],
                "model_response": response,
                **scoring,
            })

            print(f"    → {scoring['verdict'].upper():20s} | {response[:80]}")

        results["models"][model_key] = {
            "display_name": spec["display_name"],
            "responses": model_results,
        }

        # Free memory between models
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # Save
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Probe VLMs on absurd images")
    parser.add_argument("--image_dir", default="images/generated")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["llava-1.5-7b"],
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument("--output", default="results/raw_responses.json")
    args = parser.parse_args()

    probe(
        image_dir=args.image_dir,
        model_keys=args.models,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
