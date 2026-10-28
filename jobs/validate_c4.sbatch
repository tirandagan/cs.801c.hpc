#!/bin/bash
#SBATCH --job-name=vecsim-validate-c4
#SBATCH --partition=gpu-h100sxm,gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=jobs/logs/validate_c4-%j.out
#SBATCH --error=jobs/logs/validate_c4-%j.err

# validate_c4.sbatch - correctness of the device pipeline before job C4 (Task 011,
# Phase 3.5 and 4.4; spec v4 C16 and C17). Nothing here is timed for a result:
#
#   1. --validate with the golden codes: every arm, the three device arms included
#      (the host's window row for row, the oracle's top K, one answer in every
#      repetition, the fallback pass), at N = 100, 1,000 and 4,097
#   2. compute-sanitizer memcheck, racecheck and synccheck on --validate at N = 100
#   3. --real on the first 5 queries of data/shards, 2 repetitions: the loader, the
#      encoder at 999,000 rows, all four arms. Its two files go to
#      jobs/logs/validate_c4-<job>/ (never results/), for
#      `analysis.check_answers --results-dir jobs/logs/validate_c4-<job>` on the laptop.
#
# Either H100 partition will do: a correctness job needs any H100, and the GPU it
# ran on is printed below. Submitted by Claude on the author's instruction of
# 2026-10-28 06:25 (Task 011 Phase 7, deviation block), from the repository root,
# after `make` on the login node:
#     sbatch jobs/validate_c4.sbatch
#
# The binary is run directly, not through srun (see jobs/validate.sbatch).

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'
BIN=./bin/vecsim
GOLDEN=results/offline/golden_codes_cliprange.bin
SHARDS=data/shards
STAMP=$(date +%Y-%m-%d_%H%M%S)
REAL_DIR=jobs/logs/validate_c4-$SLURM_JOB_ID
mkdir -p "$REAL_DIR"

section job
echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION stamp=$STAMP"
echo "nodes=$SLURM_JOB_NODELIST cpus_per_task=$SLURM_CPUS_PER_TASK mem_per_node_mb=$SLURM_MEM_PER_NODE gpus=$SLURM_GPUS_ON_NODE visible=$CUDA_VISIBLE_DEVICES"

section cpuset
nproc
grep Cpus_allowed_list /proc/self/status

section toolchain
nvcc --version | tail -1
gcc --version | head -1

section identity
if [ ! -x "$BIN" ]; then
    echo "FATAL: $BIN is not built. On the login node: module load cuda12.8/toolkit && make ARCH=sm_90"
    exit 2
fi
cat build/build_info.h 2>/dev/null
sha256sum "$BIN" src/two_stage_gpu.cu src/main.cpp include/kernels.h

section hardware
lscpu | grep -E 'Model name|^CPU\(s\)|Socket|NUMA node\(s\)'
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.mem,power.limit $Q

section validate
GOLDEN_ARG=""
if [ -f "$GOLDEN" ]; then
    GOLDEN_ARG="--golden $GOLDEN"
else
    echo "NOTE: $GOLDEN is missing; the golden-code gate is not checked in this job"
fi
$BIN --validate $GOLDEN_ARG
VALIDATE_RC=$?
echo "validate_rc=$VALIDATE_RC"

section sanitizer
MEM_RC=0; RACE_RC=0; SYNC_RC=0
if command -v compute-sanitizer >/dev/null; then
    timeout 180 compute-sanitizer --tool memcheck --error-exitcode 99 $BIN --validate --n 100
    MEM_RC=$?
    timeout 180 compute-sanitizer --tool racecheck --error-exitcode 99 $BIN --validate --n 100
    RACE_RC=$?
    timeout 180 compute-sanitizer --tool synccheck --error-exitcode 99 $BIN --validate --n 100
    SYNC_RC=$?
    echo "(an exit code of 124 means the tool ran out of its time box, not that it found an error)"
else
    echo "compute-sanitizer not found on PATH"
    MEM_RC=127
fi

section real
REAL_RC=skipped
if [ -f "$SHARDS/manifest.json" ]; then
    $BIN --real "$SHARDS" --queries 5 --runs 2 --warmup 1 \
        --csv "$REAL_DIR/${STAMP}_c4real_h100.csv" --answers "$REAL_DIR/${STAMP}_c4ans_h100.csv"
    REAL_RC=$?
else
    echo "NOTE: $SHARDS/manifest.json is missing; push the shards with sync.sh push-analysis"
fi
echo "real_rc=$REAL_RC"

section exit
echo "validate_rc=$VALIDATE_RC memcheck_rc=$MEM_RC racecheck_rc=$RACE_RC synccheck_rc=$SYNC_RC real_rc=$REAL_RC"
[ "$VALIDATE_RC" -ne 0 ] && exit "$VALIDATE_RC"
[ "$MEM_RC" -ne 0 ] && exit "$MEM_RC"
[ "$RACE_RC" -ne 0 ] && exit "$RACE_RC"
[ "$SYNC_RC" -ne 0 ] && exit "$SYNC_RC"
[ "$REAL_RC" = skipped ] && exit 5
exit "$REAL_RC"
