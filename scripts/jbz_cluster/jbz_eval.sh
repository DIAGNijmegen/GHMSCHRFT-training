#!/bin/bash
# Run all CMPB revision models on the JBZ test set (see run_jbz_models.py).
# Afterwards: score from the PC, then delete the whole jbz_eval folder.

#SBATCH --job-name=ghm-jbz-eval
#SBATCH --ntasks=1
#SBATCH --partition=<partition>
#SBATCH --qos=<qos>
#SBATCH --nodelist=<gpu-node>
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --no-container-entrypoint
#SBATCH --output=<cluster-experiment-root>/jbz_eval/slurm-%j.out
#SBATCH --container-mounts=<cluster-experiment-root>/revision:/runs:ro,<cluster-experiment-root>/jbz_eval/code:/code:ro,<cluster-experiment-root>/jbz_eval/input:/input:ro,<cluster-experiment-root>/jbz_eval/output:/output,<cluster-experiment-root>/jbz_eval/workdir:/workdir
#SBATCH --container-image="lmmasters/ghmschrft-train:latest"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
python /code/run_jbz_models.py
