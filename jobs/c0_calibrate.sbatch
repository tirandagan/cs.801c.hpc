#!/bin/bash
#SBATCH --job-name=vecsim-c0
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c0_calibrate.sbatch - job C0: calibration, validation, probes and a pilot.
#
#   1. provenance and telemetry (lifted from smoke/hello_gpu.sbatch)
#   2. probes: numactl, the -arch of the device, a cuBLAS link test
#   3. binding to the GPU's NUMA node; stops if the allocation has no core there
#   4. --validate with the golden-code check; nothing is timed if it fails
#   5. --calibrate: t0, the pinned copy rates, B_read -> results/<stamp>_c0cal_h100.csv
#   6. a five-repetition pilot of the largest sweep points (18.4 GB pinned host
#      buffer, 3 x 10^6 rows on the device, two_stage's host selection)
#      -> results/<stamp>_c0pilot_h100.csv
#
# 👤 Submitted by the author only, from the repository root, after
# `make ARCH=sm_90` on the login node:
#     sbatch jobs/c0_calibrate.sbatch
#
# The first results file this job writes freezes the CSV schema. The second
# commit of docs/spec/midterm_predictions.md (numbers computed from this
# job's calibration file) must precede job C1.
#
# The binary is run directly, not through srun: since Slurm 22.05 a step does
# not inherit --cpus-per-task, and a one-core step would hide the OpenMP arm.
#
# Cores. The pilot's cpu_simd_omp rows run 16 threads on the GPU's NUMA node.
# A 16-core request on this cluster is split across sockets (job 1197006 got
# cores 0-7,32-39 against a GPU on cores 16-31 and stopped at the binding
# check). Asking for all 64 cores guarantees the 16 local ones, as C1 does; the
# binary is still bound to those 16 only.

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
sha256sum "$BIN" Makefile src/* include/* jobs/c0_pilot.txt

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

section probes
if command -v numactl >/dev/null; then
    echo "numactl=present ($(command -v numactl))"
    numactl --hardware
else
    echo "numactl=ABSENT (binding falls back to taskset; memory follows first touch)"
fi
if [ -x ./bin/device_probe ]; then
    ./bin/device_probe
else
    echo "bin/device_probe is not built (make builds it with bin/vecsim)"
fi
# cuBLAS: a link probe only (verdict M5). It never fails the job.
PROBE_DIR=$(mktemp -d)
cat > "$PROBE_DIR/cublas_probe.cu" <<'CUBLAS'
#include <cstdio>
#include <cublas_v2.h>
int main() {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) { std::printf("cublas_probe=create_failed\n"); return 1; }
    int version = 0;
    cublasGetVersion(handle, &version);
    cublasDestroy(handle);
    std::printf("cublas_probe=ok version=%d\n", version);
    return 0;
}
CUBLAS
if nvcc -O3 -std=c++17 "$PROBE_DIR/cublas_probe.cu" -o "$PROBE_DIR/cublas_probe" -lcublas 2>"$PROBE_DIR/log"; then
    "$PROBE_DIR/cublas_probe" || echo "cublas_probe=run_failed"
else
    echo "cublas_probe=link_failed"; head -5 "$PROBE_DIR/log"
fi
rm -rf "$PROBE_DIR"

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
        echo "       The script asks for all 64 cores; if the GPU's node is still missing, the node is not 4 x 16 cores. Check lscpu and numactl --hardware above before resubmitting."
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
    echo "validate_rc=$VALIDATE_RC calibrate_rc=$CAL_RC pilot_rc=$PILOT_RC"
}
VALIDATE_RC=skipped; CAL_RC=skipped; PILOT_RC=skipped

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

section calibrate
CAL=results/${STAMP}_c0cal_h100.csv
$BIND $BIN --calibrate --runs 30 --warmup 2 --csv "$CAL"
CAL_RC=$?
if [ "$CAL_RC" -ne 0 ]; then finish; exit "$CAL_RC"; fi

section pilot
PILOT=results/${STAMP}_c0pilot_h100.csv
$BIND $BIN --sweep-file jobs/c0_pilot.txt --runs 5 --warmup 2 --csv "$PILOT"
PILOT_RC=$?

finish
exit "$PILOT_RC"
