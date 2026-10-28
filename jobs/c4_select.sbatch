#!/bin/bash
#SBATCH --job-name=vecsim-c4
#SBATCH --partition=gpu-h100sxm,gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c4_select.sbatch - job C4: selection on the device (spec v4 C16 and C17, Task 011
# section 0.5; predictions H11, H12, H14).
#
#   1. provenance, the hardware record, binding to the GPU's NUMA node
#   2. release check: jobs/C4_READY must name the commit the binary was built from
#   3. the shards checked against their manifest by the Python code that wrote them
#   4. --validate with the golden codes, then compute-sanitizer memcheck, racecheck
#      and synccheck at N = 100, then --real on 5 queries with nothing kept;
#      nothing is timed if any of them fails
#   5. --calibrate                         -> results/<stamp>_<kind>cal_h100.csv
#   6. part 1, synthetic, 18 configurations -> results/<stamp>_<kind>_h100.csv
#   7. part 2, the real corpus, 1,000 queries x 4 arms x 30 repetitions
#                                          -> results/<stamp>_<kind>real_h100.csv
#                                             results/<stamp>_<kind>ans_h100.csv
#
# Two submissions, the same script (Task 011 Phase 7, the author's choice of
# 2026-10-28 06:25). Neither is --exclusive.
#   whole node (kind c4, order a):
#     sbatch --export=ALL,C4_KIND=c4 jobs/c4_select.sbatch
#   one GPU and 16 cores (kind c4b, order b):
#     sbatch --cpus-per-task=16 --mem=64G --export=ALL,C4_KIND=c4b jobs/c4_select.sbatch
# Which run judges the timing clauses is registered in the predictions file,
# section 9. Either partition may run it (H100 SXM or H100 NVL): the hardware
# section below and the binary's run header record which, and the paper labels
# every number with its GPU.
#
# Submitted by Claude on the author's instruction (Task 011 Phase 7, deviation
# block), possibly before the predictions are committed: SLURM keeps this script
# as submitted, but the binary, the sweep files and jobs/C4_READY are read when
# the job starts. C4_READY is written only after the author has committed the
# predictions (H11, H12, H14) and the code, so a job that starts earlier stops
# at step 2 without measuring anything. C4_READY stays untracked: it holds one
# line, git=<the built commit>, and is pushed with the tree (Task 011 Phase 7).
#
# Cores. No CPU arm is timed in C4. The host still prescales each query, picks the
# final top K and, in the frozen two_stage arm, selects the window, so the
# process is bound to the cores of the allocation that sit on the GPU's NUMA node
# and stops if there are none.
#
# The binary is run directly, not through srun (see jobs/c1_sweep.sbatch).

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'
BIN=./bin/vecsim
PY=analysis/.venv/bin/python
GOLDEN=results/offline/golden_codes_cliprange.bin
SHARDS=data/shards
STAMP=$(date +%Y-%m-%d_%H%M%S)
mkdir -p results/logs

case "${C4_KIND:-}" in
    c4)  ORDER=jobs/c4_order_a.txt ;;
    c4b) ORDER=jobs/c4_order_b.txt ;;
    *)   echo "FATAL: C4_KIND must be c4 or c4b (sbatch --export=ALL,C4_KIND=...), found '${C4_KIND:-}'"
         exit 2 ;;
esac
KIND=$C4_KIND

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
echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION stamp=$STAMP kind=$KIND order=$ORDER"
echo "nodes=$SLURM_JOB_NODELIST cpus_per_task=$SLURM_CPUS_PER_TASK mem_per_node_mb=$SLURM_MEM_PER_NODE gpus=$SLURM_GPUS_ON_NODE visible=$CUDA_VISIBLE_DEVICES"

section cpuset
nproc
grep Cpus_allowed_list /proc/self/status
taskset -cp $$

section toolchain
nvcc --version | tail -1
gcc --version | head -1
uname -r
cat /etc/rocky-release
module list 2>&1

section identity
if [ ! -x "$BIN" ]; then
    echo "FATAL: $BIN is not built. On the login node: module load cuda12.8/toolkit && make ARCH=sm_90"
    exit 2
fi
cat build/build_info.h build/flags.stamp 2>/dev/null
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
if [ ! -f build/flags.stamp ] || [ build/build_info.h -nt "$BIN" ] || [ build/flags.stamp -nt "$BIN" ]; then
    echo "FATAL: $BIN is older than build/build_info.h or build/flags.stamp: it was not linked by the make that wrote them."
    exit 4
fi
sha256sum "$BIN" Makefile src/* include/* jobs/c4_order_a.txt jobs/c4_order_b.txt
# Every later step runs these copies: a rebuild on the shared file system while
# this job runs (C4 and C4b may both be queued) cannot change what it measures.
JOBDIR=results/logs/c4-$SLURM_JOB_ID
mkdir -p "$JOBDIR"
cp "$BIN" "$ORDER" "$JOBDIR/" || { echo "FATAL: could not copy the binary to $JOBDIR"; exit 2; }
BIN=$JOBDIR/vecsim
ORDER=$JOBDIR/$(basename "$ORDER")
sha256sum "$BIN" "$ORDER"

# The predictions are committed before anything is measured (CLAUDE.md, "Predictions first").
section release
READY_COMMIT=$(sed -n 's/^git=//p' jobs/C4_READY 2>/dev/null | head -1)
echo "c4_ready=${READY_COMMIT:-absent}"
if [ "$READY_COMMIT" != "$BUILT_COMMIT" ]; then
    echo "NOT RELEASED: jobs/C4_READY names '${READY_COMMIT:-nothing}', the binary is $BUILT_COMMIT."
    echo "The predictions or the code were not committed when this job started; nothing is measured."
    exit 6
fi

section limits
echo "ulimit_l=$(ulimit -l)"
free -g

# The hardware record (spec v4 C17): what a result can be carried to other hardware with.
section hardware
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|MHz|L2|L3'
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

section binding
LOCAL_CPUS=""
if [ -z "$GPU_LOCAL" ] || ! [ "$NODE" -ge 0 ] 2>/dev/null; then
    echo "FATAL: the GPU's NUMA node could not be read; the host side cannot be placed beside the GPU."
    exit 3
fi
for c in $(expand_cpulist "$ALLOWED"); do
    for g in $(expand_cpulist "$GPU_LOCAL"); do
        [ "$c" = "$g" ] && LOCAL_CPUS+="${LOCAL_CPUS:+,}$c"
    done
done
if [ -z "$LOCAL_CPUS" ]; then
    echo "FATAL: this allocation ($ALLOWED) has no core on the GPU's NUMA node $NODE ($GPU_LOCAL)."
    exit 3
fi
BIND="numactl --physcpubind=$LOCAL_CPUS --membind=$NODE"
if ! command -v numactl >/dev/null || ! $BIND true; then
    echo "WARNING: '$BIND' is not usable here; falling back to taskset (CPU binding only)"
    BIND="taskset -c $LOCAL_CPUS"
    $BIND true || { echo "FATAL: '$BIND' failed"; exit 3; }
fi
echo "bind_command=$BIND"
echo "gpu_local_cores_in_allocation=$(echo "$LOCAL_CPUS" | tr ',' '\n' | grep -c .) of $SLURM_CPUS_PER_TASK requested"
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false

# Step 3: the binary reads the shards without hashing them, so check them here.
section shards
if [ ! -x "$PY" ]; then
    echo "FATAL: $PY is missing. From the Mac: .claude/skills/jarvis-sync/scripts/sync.sh setup-python"
    exit 2
fi
$PY -E - <<'PYEOF' || { echo "FATAL: the shards do not match their manifest"; exit 5; }
from analysis import data_real, time_ann
manifest = data_real.load_manifest()
checked = time_ann.verify_shards(manifest, 1_000_000)
queries = data_real.load_queries(manifest)
print(f"shards: {len(checked)} files match the manifest; queries: {queries.vectors.shape[0]} match")
PYEOF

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
    echo "validate_rc=$VALIDATE_RC calibrate_rc=$CAL_RC synthetic_rc=$SYN_RC real_rc=$REAL_RC"
}
VALIDATE_RC=skipped; CAL_RC=skipped; SYN_RC=skipped; REAL_RC=skipped

# Correctness gates interpretation: nothing below runs unless every arm validates.
section validate
if [ ! -f "$GOLDEN" ]; then
    echo "FATAL: $GOLDEN is missing, so the encoder gate cannot run. Push the tree again."
    finish; exit 3
fi
$BIND $BIN --validate --golden "$GOLDEN"
VALIDATE_RC=$?
if [ "$VALIDATE_RC" -ne 0 ]; then finish; exit "$VALIDATE_RC"; fi

# The new kernels have not run under the sanitizer anywhere else (the queue left
# no room for a separate validate job). N = 100 keeps a partial final block.
section sanitizer
for TOOL in memcheck racecheck synccheck; do
    timeout 300 compute-sanitizer --tool "$TOOL" --error-exitcode 99 $BIN --validate --n 100 > "results/logs/sanitizer-$TOOL-$SLURM_JOB_ID.log" 2>&1
    RC=$?
    tail -3 "results/logs/sanitizer-$TOOL-$SLURM_JOB_ID.log"
    echo "${TOOL}_rc=$RC"
    if [ "$RC" -ne 0 ]; then
        VALIDATE_RC="sanitizer_${TOOL}_$RC"
        finish; exit 7
    fi
done

# The real-corpus path has not run before this job: 5 queries, nothing kept, so a
# loader or arm failure stops the job before any results file is created.
section real_smoke
$BIND $BIN --real "$SHARDS" --queries 5 --runs 2 --warmup 1 --csv /dev/null --answers /dev/null
SMOKE_RC=$?
echo "real_smoke_rc=$SMOKE_RC"
if [ "$SMOKE_RC" -ne 0 ]; then VALIDATE_RC="real_smoke_$SMOKE_RC"; finish; exit 8; fi

# Every job measures its own constants: the launch constant, the pinned copy
# rates and the read bandwidth of this GPU.
section calibrate
$BIND $BIN --calibrate --runs 30 --warmup 2 --csv "results/${STAMP}_${KIND}cal_h100.csv"
CAL_RC=$?
if [ "$CAL_RC" -ne 0 ]; then finish; exit "$CAL_RC"; fi

section synthetic
$BIND $BIN --sweep-file "$ORDER" --runs 30 --warmup 2 --csv "results/${STAMP}_${KIND}_h100.csv"
SYN_RC=$?
if [ "$SYN_RC" -ne 0 ]; then finish; exit "$SYN_RC"; fi

section real
$BIND $BIN --real "$SHARDS" --runs 30 --warmup 2 \
    --csv "results/${STAMP}_${KIND}real_h100.csv" --answers "results/${STAMP}_${KIND}ans_h100.csv"
REAL_RC=$?

finish
exit "$REAL_RC"
