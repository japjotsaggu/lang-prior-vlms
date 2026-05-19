### Do language priors override visual grounding in VLMs under semantic contradiction?

---

## Overview

Vision-language models are trained on vast amounts of text, giving them strong priors about what the world looks like. But when the image directly contradicts those priors, does the model ground its answer in what it sees, or in what it expects?

This is probed systematically using **absurd contradiction images** generated with Stable Diffusion: scenes that are visually coherent but semantically implausible. Each image is paired with a question designed so that a model defaulting to language priors will give a specific, verifiably wrong answer.

Beyond behavioural scoring, the cross-modal attention maps are extracted to understand whether prior-dominated failures reflect a lack of visual grounding at the attention level.

---

**`generate_images.py`**: generates all 19 absurd images from hand-designed prompts with explicit negative prompts to suppress the language-prior appearance (e.g. suppressing yellow when generating a blue banana).

**`probe_vlms.py`**: runs each probe question against supported VLMs and scores responses as `grounded`, `prior_dominated`, or `uncertain` using keyword matching against the expected correct and prior answers.

**`analyse_results.py`**: produces per-model, per-category summary statistics and visualisations.

**`attention_analysis.py`**: extracts cross-modal attention from the last 4 transformer layers of LLaVA, averaged over heads. For each response, computes the fraction of attention mass falling inside the manually-defined region-of-interest (ROI) around the visual contradiction. Produces heatmap overlays, grounded vs prior-dominated comparison figures, and a quantitative ROI mass summary.

---

## Attention analysis

The core mechanistic hypothesis: when a model gives a prior-dominated answer, attention is diffuse or concentrated away from the contradictory region, implying that the model is not processing what makes the image absurd.

This is tested by comparing mean ROI attention mass between grounded and prior-dominated responses across all 19 probes. If the hypothesis holds, grounded responses show significantly higher attention concentration on the contradictory region, providing evidence that prior domination is not purely a decoding artefact but reflects a failure of visual grounding upstream in the attention mechanism.

---

## Models

| Model | Size |
|-------|------|
| LLaVA-1.5 7B | 7B |
| LLaVA-1.5 13B | 13B |
| Idefics2 8B | 8B |

---

## Relation to dissertation

This project is a companion to my MSc dissertation which benchmarks 3D spatial reasoning in VLMs. Where the dissertation asks *what* VLMs fail to reason about spatially, this project asks *why*: probing language prior dominance as a systematic failure mode in static scenes before it compounds in dynamic, multi-viewpoint settings.

---
