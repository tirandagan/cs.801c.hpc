#!/bin/bash
#SBATCH --job-name=vecsim-validate
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=jobs/logs/validate-%j.out
#SBATCH --error=jobs/logs/validate-%j.err

# validate.sbatch - correctness only: --validate, the golden-code check and
# compute-sanitizer. At most five minutes on one GPU.
#
# This is the one job Claude may submit (Task 005, section 2). It writes
# nothing to results/, and no timing it prints may be quoted: sanitizer runs
# are orders of magnitude slower than the kernels they check.
#
# Submit from the repository root, after `make ARCH=sm_90` on the login node:
#     sbatch jobs/validate.sbatch
#
# The binary is run directly, not through srun: since Slurm 22.05 a step does
# not inherit --cpus-per-task, and a one-core step would hide the OpenMP arm.

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'
BIN=./bin/vecsim
GOLDEN=results/offline/golden_codes_cliprange.bin

section job
echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
echo "nodes=$SLURM_JOB_NODELIST cpus_per_task=$SLURM_CPUS_PER_TASK mem_per_node_mb=$SLURM_MEM_PER_NODE gpus=$SLURM_GPUS_ON_NODE visible=$CUDA_VISIBLE_DEVICES"

section cpuset
nproc
grep Cpus_allowed_list /proc/self/status

section toolchain
nvcc --version | tail -1
gcc --version | head -1

section identity
git rev-parse --short HEAD 2>/dev/null || cat BUILD_INFO 2>/dev/null || echo "no git, no BUILD_INFO"
if [ ! -x "$BIN" ]; then
    echo "FATAL: $BIN is not built. On the login node: module load cuda12.8/toolkit && make ARCH=sm_90"
    exit 2
fi
sha256sum "$BIN"
cat build/build_info.h 2>/dev/null

section gpu
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version $Q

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

# The sanitizer passes use N = 100 only. That size still has a partial final
# block (100 is not a multiple of 8), which is where a missing bounds guard
# shows. The three-size gate is the plain run above.
section sanitizer
MEM_RC=0; RACE_RC=0; SYNC_RC=0
if command -v compute-sanitizer >/dev/null; then
    timeout 80 compute-sanitizer --tool memcheck --error-exitcode 99 $BIN --validate --n 100
    MEM_RC=$?
    timeout 60 compute-sanitizer --tool racecheck --error-exitcode 99 $BIN --validate --n 100
    RACE_RC=$?
    timeout 60 compute-sanitizer --tool synccheck --error-exitcode 99 $BIN --validate --n 100
    SYNC_RC=$?
    echo "(an exit code of 124 means the tool ran out of its time box, not that it found an error)"
else
    echo "compute-sanitizer not found on PATH"
    MEM_RC=127
fi

section exit
echo "validate_rc=$VALIDATE_RC memcheck_rc=$MEM_RC racecheck_rc=$RACE_RC synccheck_rc=$SYNC_RC"
[ "$VALIDATE_RC" -ne 0 ] && exit "$VALIDATE_RC"
[ "$MEM_RC" -ne 0 ] && exit "$MEM_RC"
[ "$RACE_RC" -ne 0 ] && exit "$RACE_RC"
exit "$SYNC_RC"
