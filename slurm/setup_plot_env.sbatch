#!/bin/bash
# 11-24: tiny venv with matplotlib for paper/make_figures.py on a CPU node (no env on the cluster has matplotlib;
# figures must not be made on the Mac or the login node).  sbatch -J kv4plotenv -p short -c 2 --mem=8G -t 00:30:00 slurm/setup_plot_env.sbatch
#SBATCH -o logs/%x-%j.out
set -euxo pipefail
E=/scratch/$USER/envs/plot
[ -x $E/bin/python ] || /scratch/$USER/envs/kv4base/bin/python -m venv $E
export PIP_CACHE_DIR=/scratch/$USER/pip_cache
$E/bin/pip install -q "matplotlib==3.9.2"
$E/bin/python -c "import matplotlib; print('MATPLOTLIB OK', matplotlib.__version__)"
