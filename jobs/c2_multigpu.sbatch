#!/bin/bash
#SBATCH --job-name=vecsim-c2
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c2_multigpu.sbatch - job C2: the shard scan on the four GPUs of one node (H7).
#
#   1. provenance and telemetry (lifted from smoke/hello_gpu.sbatch)
#   2. placement of every GPU, logged
#   3. --validate: with four devices visible this also validates gpu_shard on
#      2 and 4 devices, which a one-GPU job cannot
#   4. --calibrate on every device   -> results/<stamp>_c2cal_h100.csv
#   5. the shard sweep, jobs/c2_order.txt, strong-scaling points first
#                                    -> results/<stamp>_c2_h100.csv
#
# 👤 Submitted by the author only, from the repository root:
#     sbatch jobs/c2_multigpu.sbatch
#
# Placement. The four GPUs sit on more than one NUMA node, so the process is
# not bound to one of them; OpenMP spreads its one thread per device over the
# allocated cores and the log records where each GPU is. H7 is read in the
# resident scope, where the host only launches and copies 4 bytes per vector.
#
# The binary is run directly, not through srun: since Slurm 22.05 a step does
# not inherit --cpus-per-task.

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'
BIN=./bin/vecsim
GOLDEN=results/offline/golden_codes_cliprange.bin
STAMP=$(date +%Y-%m-%d_%H%M%S)
mkdir -p results/logs

section job
echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
echo "nodes=$SLURM_JOB_NODELIST cpus_per_task=$SLURM_CPUS_PER_TASK mem_per_node_mb=$SLURM_MEM_PER_NODE gpus=$SLURM_GPUS_ON_NODE visible=$CUDA_VISIBLE_DEVICES"

section cpuset
nproc
grep Cpus_allowed_list /proc/self/status
taskset -cp $$

section cpu
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|MHz|L2|L3'

section toolchain
nvcc --version | tail -1
gcc --version | head -1
uname -r
cat /etc/rocky-release
module list 2>&1

section identity
git rev-parse --short HEAD 2>/dev/null || cat BUILD_INFO 2>/dev/null || echo "no git, no BUILD_INFO"
if [ ! -x "$BIN" ]; then
    echo "FATAL: $BIN is not built. On the login node: module load cuda12.8/toolkit && make ARCH=sm_90"
    exit 2
fi
cat build/build_info.h build/flags.stamp 2>/dev/null
# The rows this job writes name the commit they were built from. Refuse to
# measure with a binary that is stale, built from uncommitted sources, or
# relabelled through the environment (sbatch exports the login shell's).
unset VECSIM_GIT_COMMIT
PUSHED_COMMIT=$(sed -n 's/^git=//p' BUILD_INFO 2>/dev/null | head -1)
BUILT_COMMIT=$(sed -n 's/^#define VECSIM_GIT_COMMIT "\(.*\)"$/\1/p' build/build_info.h 2>/dev/null)
echo "pushed_commit=${PUSHED_COMMIT:-none} built_commit=${BUILT_COMMIT:-none}"
case "$BUILT_COMMIT" in
    ""|unknown|*-dirty)
        echo "FATAL: the binary's commit is '${BUILT_COMMIT:-none}'. Commit, push and rebuild before a measurement job."
        exit 4 ;;
esac
if [ "$BUILT_COMMIT" != "$PUSHED_COMMIT" ]; then
    echo "FATAL: the binary was built from $BUILT_COMMIT but the pushed tree is ${PUSHED_COMMIT:-unknown}. Rebuild on the login node."
    exit 4
fi
# The Makefile rewrites a stamp only when the commit or the flag set changes,
# and it does so before it compiles; the link comes last. A make that failed or
# was interrupted after such a change leaves a stamp newer than the binary, and
# so does a make of another target alone (bin/device_probe). A failed make that
# changed neither stamp is not seen here.
if [ ! -f build/flags.stamp ] || [ build/build_info.h -nt "$BIN" ] || [ build/flags.stamp -nt "$BIN" ]; then
    echo "FATAL: $BIN is older than build/build_info.h or build/flags.stamp (or flags.stamp is missing): it was not linked by the make that wrote them. Run make on the login node and submit again."
    exit 4
fi
sha256sum "$BIN" Makefile src/* include/* jobs/c2_order.txt

section limits
echo "ulimit_l=$(ulimit -l)"
df -h /local 2>/dev/null || echo "/local: not present"
free -g

section gpu_static
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version,vbios_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,compute_mode,persistence_mode,mig.mode.current $Q

section topology
nvidia-smi topo -m
echo "cpus_allowed=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
GPU_COUNT=0
for BUS in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f'); do
    SYS=/sys/bus/pci/devices/${BUS:4}
    echo "gpu=$GPU_COUNT bus=$BUS numa_node=$(cat "$SYS/numa_node" 2>/dev/null || echo unknown) local_cpulist=$(cat "$SYS/local_cpulist" 2>/dev/null || echo unknown)"
    GPU_COUNT=$((GPU_COUNT + 1))
done
if [ "$GPU_COUNT" -lt 4 ]; then
    echo "FATAL: $GPU_COUNT GPUs visible; the shard sweep needs 4 (--gres=gpu:4)"
    exit 3
fi

section tenants
uptime
squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M"
nvidia-smi --query-compute-apps=pid,process_name,used_memory $Q

export OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=false

section gpu_before
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory,clocks_throttle_reasons.active $Q
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks_throttle_reasons.active \
           $Q -lms 1000 > results/logs/gpu-telemetry-$SLURM_JOB_ID.csv &
SAMPLER=$!
finish() {
    kill $SAMPLER 2>/dev/null
    wait $SAMPLER 2>/dev/null
    section gpu_after
    nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active $Q
    section exit
    echo "validate_rc=$VALIDATE_RC calibrate_rc=$CAL_RC sweep_rc=$SWEEP_RC"
}
VALIDATE_RC=skipped; CAL_RC=skipped; SWEEP_RC=skipped

# Correctness gates interpretation: nothing below runs unless every arm validates.
section validate
if [ ! -f "$GOLDEN" ]; then
    echo "FATAL: $GOLDEN is missing, so the encoder gate cannot run. Push the tree again."
    finish; exit 3
fi
GOLDEN_ARG="--golden $GOLDEN"
$BIN --validate $GOLDEN_ARG
VALIDATE_RC=$?
if [ "$VALIDATE_RC" -ne 0 ]; then finish; exit "$VALIDATE_RC"; fi

# Every job measures its own constants, here on each of the four devices.
section calibrate
$BIN --calibrate --runs 30 --warmup 2 --csv "results/${STAMP}_c2cal_h100.csv"
CAL_RC=$?
if [ "$CAL_RC" -ne 0 ]; then finish; exit "$CAL_RC"; fi

section shard_sweep
$BIN --sweep-file jobs/c2_order.txt --runs 30 --warmup 2 --csv "results/${STAMP}_c2_h100.csv"
SWEEP_RC=$?

finish
exit "$SWEEP_RC"
