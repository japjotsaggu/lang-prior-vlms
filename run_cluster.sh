#!/bin/bash
#SBATCH --job-name=absurd-vlm-probe
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# ── Usage ──────────────────────────────────────────────────────────────────────
# Submit the full pipeline:   sbatch run_cluster.sh
# Submit a single step:       sbatch run_cluster.sh --step generate
#                             sbatch run_cluster.sh --step probe
#                             sbatch run_cluster.sh --step analyse
#                             sbatch run_cluster.sh --step attention
# ──────────────────────────────────────────────────────────────────────────────

set -e

# Parse optional --step argument
STEP="all"
while [[ $# -gt 0 ]]; do
    case $1 in
        --step) STEP="$2"; shift 2 ;;
        *) shift ;;
    esac
done

echo "============================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURMD_NODENAME"
echo "GPU:      $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "Step:     $STEP"
echo "============================================"

# ── Environment ────────────────────────────────────────────────────────────────
module load cuda/12.1       # adjust to your cluster's module name
module load python/3.10     # adjust as needed

# Activate your venv (create once with: python -m venv .venv && pip install -r requirements-cluster.txt)
source .venv/bin/activate

# Cache models on scratch to avoid re-downloading
export HF_HOME=${SCRATCH:-/tmp}/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
mkdir -p logs

# ── Pipeline steps ─────────────────────────────────────────────────────────────

run_generate() {
    echo "[1/4] Generating images..."
    python src/generate_images.py \
        --output_dir images/generated \
        --device cuda \
        --steps 30
}

run_probe() {
    echo "[2/4] Probing VLMs..."
    python src/probe_vlms.py \
        --image_dir images/generated \
        --models llava-1.5-7b idefics2 \
        --output results/raw_responses.json \
        --device cuda
}

run_analyse() {
    echo "[3/4] Analysing results..."
    python src/analyse_results.py \
        --input results/raw_responses.json \
        --chart results/summary_chart.png \
        --report results/report.md
}

run_attention() {
    echo "[4/4] Running attention analysis..."
    python src/attention_analysis.py \
        --image_dir images/generated \
        --responses results/raw_responses.json \
        --model llava-1.5-7b \
        --output_dir results/attention \
        --device cuda
}

case $STEP in
    all)
        run_generate
        run_probe
        run_analyse
        run_attention
        ;;
    generate)  run_generate ;;
    probe)     run_probe ;;
    analyse)   run_analyse ;;
    attention) run_attention ;;
    *)
        echo "Unknown step: $STEP"
        echo "Valid options: all | generate | probe | analyse | attention"
        exit 1
        ;;
esac

echo "Done: $STEP"
