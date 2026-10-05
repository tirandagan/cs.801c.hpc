#!/bin/bash
#SBATCH --job-name=vecsim-c1
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c1_sweep.sbatch - job C1: the single-GPU sweep, run twice in two shuffled orders.
#
#   1. provenance and telemetry (lifted from smoke/hello_gpu.sbatch)
#   2. binding to the GPU's NUMA node; stops if the allocation has no core there
#   3. --validate with the golden-code check; nothing is timed if it fails
#   4. --calibrate, in this job and this binary -> results/<stamp>_c1cal_h100.csv
#   5. the sweep in order A                     -> results/<stamp>_c1a_h100.csv
#   6. the sweep in order B                     -> results/<stamp>_c1b_h100.csv
#
# The two orders hold the same 52 configurations (jobs/c1_order_a.txt,
# jobs/c1_order_b.txt). Each run is analysed on its own, and a hypothesis is
# decided only if both runs agree (predictions file, rule 4), so each run has
# its own file.
#
# 👤 Submitted by the author only, from the repository root:
#     sbatch jobs/c1_sweep.sbatch
# NOT BEFORE the second commit of ai_docs/prep/midterm_predictions.md, which
# holds the times predicted from job C0's calibration.
#
# Cores. H2 compares the GPU with cpu_simd_omp at 16 threads on the GPU's NUMA
# node. A 16-core allocation on this cluster is split across sockets (the
# validate job of 2026-10-05 got 8 local cores of 16), which would leave H2
# unresolved. This job therefore asks for all 64 cores of the node, which
# guarantees the 16 local ones and keeps other jobs off the node while it runs,
# and it stops if fewer than 16 local cores are allocated. To run on a smaller
# allocation and read H2 at fewer threads instead:
#     sbatch --cpus-per-task=16 --export=ALL,MIN_LOCAL_CORES=1 jobs/c1_sweep.sbatch
#
# The binary is run directly, not through srun: since Slurm 22.05 a step does
# not inherit --cpus-per-task, and a one-core step would hide the OpenMP arm.

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'
BIN=./bin/vecsim
GOLDEN=results/offline/golden_codes_cliprange.bin
STAMP=$(date +%Y-%m-%d_%H%M%S)
mkdir -p results/logs

# "0-3,8" -> "0 1 2 3 8"
expand_cpulist() {
    local part lo hi out="" IFS=','
    for part in $1; do
        lo=${part%-*}
        hi=${part#*-}
        for ((c = lo; c <= hi; c++)); do out+="$c "; done
    done
    echo "$out"
}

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
sha256sum "$BIN" Makefile src/* include/* jobs/c1_order_a.txt jobs/c1_order_b.txt

section limits
echo "ulimit_l=$(ulimit -l)"
df -h /local 2>/dev/null || echo "/local: not present"
free -g

section gpu_static
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version,vbios_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,compute_mode,persistence_mode,mig.mode.current $Q

section topology
nvidia-smi topo -m
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f')
SYS=/sys/bus/pci/devices/${BUS:4}
GPU_LOCAL=$(cat "$SYS/local_cpulist" 2>/dev/null)
NODE=$(cat "$SYS/numa_node" 2>/dev/null || echo -1)
ALLOWED=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
echo "gpu_local_cpulist=${GPU_LOCAL:-unknown}"
echo "gpu_numa_node=$NODE"
echo "cpus_allowed=$ALLOWED"

section tenants
uptime
squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M"
nvidia-smi --query-compute-apps=pid,process_name,used_memory $Q

# Bind to the cores of this allocation that sit on the GPU's NUMA node.
# --gres-flags=enforce-binding does nothing on JARVIS (gres.conf has no Cores=).
section binding
LOCAL_CPUS=""
if [ -n "$GPU_LOCAL" ] && [ "$NODE" -ge 0 ]; then
    for c in $(expand_cpulist "$ALLOWED"); do
        for g in $(expand_cpulist "$GPU_LOCAL"); do
            [ "$c" = "$g" ] && LOCAL_CPUS+="${LOCAL_CPUS:+,}$c"
        done
    done
    if [ -z "$LOCAL_CPUS" ]; then
        echo "FATAL: this allocation ($ALLOWED) has no core on the GPU's NUMA node $NODE ($GPU_LOCAL)."
        echo "       Resubmit; asking for more cores (--cpus-per-task=32 or 64) raises the odds."
        exit 3
    fi
    # Preferred: CPUs and memory on the GPU's node. If numactl is absent or
    # refuses, bind the CPUs with taskset; memory then follows first touch,
    # which lands on the same node because every thread runs there.
    BIND="numactl --physcpubind=$LOCAL_CPUS --membind=$NODE"
    if ! command -v numactl >/dev/null || ! $BIND true; then
        echo "WARNING: '$BIND' is not usable here; falling back to taskset (CPU binding only)"
        BIND="taskset -c $LOCAL_CPUS"
        $BIND true || { echo "FATAL: '$BIND' failed"; exit 3; }
    fi
else
    echo "WARNING: the GPU's NUMA node is unknown; running unbound"
    BIND=""
fi
N_LOCAL=$(echo "$LOCAL_CPUS" | tr ',' '\n' | grep -c .)
echo "bind_command=${BIND:-none}"
echo "gpu_local_cores_in_allocation=$N_LOCAL of $SLURM_CPUS_PER_TASK requested"
if [ -n "$BIND" ] && [ "$N_LOCAL" -lt 16 ]; then
    echo "PLACEMENT WARNING: fewer than 16 GPU-local cores. cpu_simd_omp runs $N_LOCAL threads where 16"
    echo "were asked for, and its rows say so. H2 is then read at $N_LOCAL threads (verdict M5)."
fi
MIN_LOCAL_CORES=${MIN_LOCAL_CORES:-16}
# Each test is written as "not at least" so that a value that is not a number stops the job.
if ! [ "$MIN_LOCAL_CORES" -ge 1 ] 2>/dev/null; then
    echo "FATAL: MIN_LOCAL_CORES='$MIN_LOCAL_CORES' is not a whole number of at least 1"
    exit 3
fi
# Also stops when the GPU's NUMA node could not be read: N_LOCAL is then 0.
if ! [ "$N_LOCAL" -ge "$MIN_LOCAL_CORES" ] 2>/dev/null; then
    echo "FATAL: MIN_LOCAL_CORES=$MIN_LOCAL_CORES and only $N_LOCAL GPU-local cores were allocated"
    exit 3
fi
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false

section gpu_before
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory,clocks_throttle_reasons.active $Q
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks_throttle_reasons.active \
           $Q -lms 1000 > results/logs/gpu-telemetry-$SLURM_JOB_ID.csv &
SAMPLER=$!
finish() {
    kill $SAMPLER 2>/dev/null
    wait $SAMPLER 2>/dev/null
    section gpu_after
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active $Q
    section exit
    echo "validate_rc=$VALIDATE_RC calibrate_rc=$CAL_RC order_a_rc=$A_RC order_b_rc=$B_RC"
}
VALIDATE_RC=skipped; CAL_RC=skipped; A_RC=skipped; B_RC=skipped

# Correctness gates interpretation: nothing below runs unless every arm validates.
section validate
if [ ! -f "$GOLDEN" ]; then
    echo "FATAL: $GOLDEN is missing, so the encoder gate cannot run. Push the tree again."
    finish; exit 3
fi
GOLDEN_ARG="--golden $GOLDEN"
$BIND $BIN --validate $GOLDEN_ARG
VALIDATE_RC=$?
if [ "$VALIDATE_RC" -ne 0 ]; then finish; exit "$VALIDATE_RC"; fi

# Every job measures its own constants; nothing is carried over from C0.
section calibrate
$BIND $BIN --calibrate --runs 30 --warmup 2 --csv "results/${STAMP}_c1cal_h100.csv"
CAL_RC=$?
if [ "$CAL_RC" -ne 0 ]; then finish; exit "$CAL_RC"; fi

section sweep_order_a
$BIND $BIN --sweep-file jobs/c1_order_a.txt --runs 30 --warmup 2 --csv "results/${STAMP}_c1a_h100.csv"
A_RC=$?
if [ "$A_RC" -ne 0 ]; then finish; exit "$A_RC"; fi

section sweep_order_b
$BIND $BIN --sweep-file jobs/c1_order_b.txt --runs 30 --warmup 2 --csv "results/${STAMP}_c1b_h100.csv"
B_RC=$?

finish
exit "$B_RC"
