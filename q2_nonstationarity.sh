#!/bin/bash
#SBATCH --job-name=gsg-q2-nonstat
#SBATCH --output=gsg_q2_nonstationarity_%j.log
#SBATCH --error=gsg_q2_nonstationarity_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=bigbatch
#SBATCH --time=2-00:00:00
#
# Question 2 diagnostic: do K2,2 and K3,3 fail because both sides learn at once?
#
# Runs experiments/q2_nonstationarity.py: on K2,2 (A4) and K3,3 (A7), 100 seeds each, the
# independent variant is trained three ways with the first run's schedule:
#   both             everyone learns (reproduces the first run's independent runs exactly)
#   guessers_only    signallers fixed to a perfect tracking code
#   signallers_only  guessers fixed to read their own light
# and the success rates are compared (Wilson CIs, Fisher tests with Holm correction).
#
# RESUMING: finished runs are saved to results/question2/nonstationarity/runs.jsonl; submit
# the same command again after a timeout and finished runs are skipped.
#
# Submit FROM the repo root:   sbatch q2_nonstationarity.sh
# Options: GSG_NS_SEEDS=100, GSG_NS_CONDITIONS=A4,A7, GSG_NS_ARMS=both,guessers_only,signallers_only,
#          GSG_NS_STAGE=train|analyse|all
#
# Outputs:
#   gsg_q2_nonstationarity_<jobid>.log
#   results/question2/nonstationarity/runs.jsonl, summary.csv, figures/one_sided_vs_joint.png

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_ROOT"

if [ ! -f experiments/q2_nonstationarity.py ]; then
    echo "ERROR: $REPO_ROOT is not the repo root (no experiments/q2_nonstationarity.py)." >&2
    exit 1
fi

mkdir -p results/question2/logs results/question2/nonstationarity

if [ -n "${GSG_PYTHON:-}" ]; then
    PYTHON="$GSG_PYTHON"
elif [ -x "${VIRTUAL_ENV:-}/bin/python" ]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    PYTHON="python"
fi
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.venv/bin/activate"
    PYTHON="python"
fi

export GSG_WORKERS="${GSG_WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 4)}}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="results/question2/logs/q2_nonstationarity_${TIMESTAMP}.log"

echo "Started at:   $(date)"
echo "Repo root:    $REPO_ROOT"
echo "Python:       $($PYTHON --version 2>&1)"
echo "Workers:      $GSG_WORKERS"
echo "Run log:      $RUN_LOG"
echo

PYTHONUNBUFFERED=1 "$PYTHON" experiments/q2_nonstationarity.py --stage "${GSG_NS_STAGE:-all}" 2>&1 | tee "$RUN_LOG"

echo
echo "Done at:      $(date)"
