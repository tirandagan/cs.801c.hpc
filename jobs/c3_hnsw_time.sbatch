#!/bin/bash
#SBATCH --job-name=vecsim-c3
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c3_hnsw_time.sbatch - job C3: H8's FAISS indexes timed on one core of the node
# type that ran the GPU scan (spec v4 C14; predictions file, H8 clause (c)).
#
#   1. provenance (the blocks of jobs/c1_sweep.sbatch)
#   2. binding to the GPU's NUMA node; stops if the allocation has no core there
#   3. analysis.time_ann: builds HNSW build A and IVF-Flat on the local cores,
#      holds both to H8's gate, then pins its searching thread to the last local
#      core and times one query per call -> results/<stamp>_c3{hnsw,acc,cal}_h100.csv
#      and results/<stamp>_c3hnsw_h100.json
#
# The GPU is allocated and idle: the index is timed on the CPU of a node of the
# type whose H100 ran job C1 (C1 ran on g011; this job may land on another
# gpu-h100sxm node, and the sidecar names the host). All 64 cores keep other jobs
# off the node's memory system while it runs, as in C1.
#
# Time. One core scanning the 10^6 FP32 rows took about 415 ms in C1, so IVF at
# 1,000 lists costs about that per query; with the gates, the untimed pass and the
# timed passes the job needs about 1.5 to 2.1 hours (audit of 2026-10-27). The
# limit is 4 hours. The calibration and accuracy files are written as soon as they
# exist; the timed rows at the end.
#
# 👤 Submitted by the author only, from ~/cs801c on the login node:
#     sbatch jobs/c3_hnsw_time.sbatch
# NOT BEFORE: H8 clause (c) and its section 9 entries are committed; the analysis
# code, docs/spec/ and this script are committed and pushed with
# `.claude/skills/jarvis-sync/scripts/sync.sh push-analysis`, so that
# ANALYSIS_INFO names a clean commit and ANALYSIS_SHA256 lists the pushed files;
# and `sync.sh setup-python` has built analysis/.venv on the login node.
#
# Python runs directly, not through srun, as the binary does in C1.

set -o pipefail
section() { echo; echo "=== $1 ==="; }
PY=analysis/.venv/bin/python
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
echo "host=$(hostname) date=$(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION stamp=$STAMP"
echo "nodes=$SLURM_JOB_NODELIST cpus_per_task=$SLURM_CPUS_PER_TASK mem_per_node_mb=$SLURM_MEM_PER_NODE gpus=$SLURM_GPUS_ON_NODE visible=$CUDA_VISIBLE_DEVICES"

section cpuset
nproc
grep Cpus_allowed_list /proc/self/status
taskset -cp $$

section cpu
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|MHz|L2|L3|Flags' | cut -c1-400
uname -r
cat /etc/rocky-release

section identity
# The rows this job writes name the analysis commit. Refuse to measure with code
# that is uncommitted, was never pushed with its stamp, or changed since the push.
if [ ! -f ANALYSIS_INFO ] || [ ! -f ANALYSIS_SHA256 ]; then
    echo "FATAL: ANALYSIS_INFO or ANALYSIS_SHA256 is missing. Push with sync.sh push-analysis and resubmit."
    exit 4
fi
cat ANALYSIS_INFO
ANALYSIS_COMMIT=$(sed -n 's/^git=//p' ANALYSIS_INFO | head -1)
case "$ANALYSIS_COMMIT" in
    ""|unknown|*-dirty)
        echo "FATAL: the analysis code is at '${ANALYSIS_COMMIT:-none}'. Commit, push-analysis, resubmit."
        exit 4 ;;
esac
if ! sha256sum --quiet -c ANALYSIS_SHA256; then
    echo "FATAL: a file differs from the one pushed with commit $ANALYSIS_COMMIT. push-analysis again."
    exit 4
fi
echo "files_match_push=$(grep -c . ANALYSIS_SHA256)"

section python
if [ ! -x "$PY" ]; then
    echo "FATAL: $PY is missing. From the Mac: .claude/skills/jarvis-sync/scripts/sync.sh setup-python"
    exit 2
fi
$PY -E -c 'import sys, numpy, faiss; print("python", sys.version.split()[0], "numpy", numpy.__version__, "faiss", faiss.__version__); print("faiss_compile_options", faiss.get_compile_options())'
# The venv must hold exactly the versions pushed with this commit.
$PY -E - <<'PYEOF' || exit 5
import importlib.metadata, re, sys
from packaging.markers import Marker
norm = lambda name: re.sub(r"[-_.]+", "-", name.lower())
want = {}
for line in open("analysis/requirements-jarvis.txt"):
    m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)\s*(?:;\s*([^\\]+?))?\s*\\?$", line)
    if m and (m.group(3) is None or Marker(m.group(3)).evaluate()):
        want[norm(m.group(1))] = m.group(2)
have = {norm(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
wrong = {n: (v, have.get(n)) for n, v in want.items() if have.get(n) != v}
if wrong:
    print("FATAL: the venv differs from analysis/requirements-jarvis.txt:", wrong)
    sys.exit(5)
print(f"venv matches analysis/requirements-jarvis.txt: {len(want)} packages")
PYEOF

section limits
free -g
df -h . | tail -1

section topology
nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv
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

# Bind to the cores of this allocation that sit on the GPU's NUMA node, and keep
# the index's memory there. The searches then pin themselves to the first of them.
section binding
LOCAL_CPUS=""
if [ -z "$GPU_LOCAL" ] || ! [ "$NODE" -ge 0 ] 2>/dev/null; then
    echo "FATAL: the GPU's NUMA node could not be read; the core cannot be placed beside the GPU."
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
# The last local core: core 0 of a node carries most housekeeping and interrupts.
SEARCH_CPU=${LOCAL_CPUS##*,}
BIND="numactl --physcpubind=$LOCAL_CPUS --membind=$NODE"
if ! command -v numactl >/dev/null || ! $BIND true; then
    echo "WARNING: '$BIND' is not usable here; falling back to taskset (CPU binding only)"
    BIND="taskset -c $LOCAL_CPUS"
    $BIND true || { echo "FATAL: '$BIND' failed"; exit 3; }
fi
N_LOCAL=$(echo "$LOCAL_CPUS" | tr ',' '\n' | grep -c .)
echo "bind_command=$BIND"
echo "gpu_local_cores_in_allocation=$N_LOCAL of $SLURM_CPUS_PER_TASK requested"
echo "search_cpu=$SEARCH_CPU"

# One controlled configuration: log, then clear, what sbatch copied in from the
# login shell that could change threads, binding, the SIMD level or imports.
section environment
env | grep -E '^(OMP_|GOMP_|KMP_|OPENBLAS|MKL_|FAISS_|PYTHON)' || echo "none set"
unset OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND OMP_WAIT_POLICY GOMP_CPU_AFFINITY \
      OPENBLAS_NUM_THREADS MKL_NUM_THREADS FAISS_OPT_LEVEL PYTHONPATH PYTHONHOME
export OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
export C3_BIND="$BIND" C3_MEMBIND_NODE="$NODE"

# The search core's frequency policy and interrupt count, before and after.
core_report() {
    local f=/sys/devices/system/cpu/cpu$SEARCH_CPU/cpufreq
    echo "core=$SEARCH_CPU governor=$(cat $f/scaling_governor 2>/dev/null) cur_khz=$(cat $f/scaling_cur_freq 2>/dev/null) thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
    awk -v cpu="CPU$SEARCH_CPU" 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == cpu) col = i + 1; next }
        col && $col ~ /^[0-9]+$/ { total += $col } END { print "interrupts_on_search_core=" total }' /proc/interrupts
}
section core_before
core_report

section time_ann
$BIND $PY -E -m analysis.time_ann --rows 1000000 --stamp "$STAMP" \
    --search-cpu "$SEARCH_CPU" --out-dir results --require-clean
RC=$?

section core_after
core_report

section exit
uptime
ls -la results/"${STAMP}"_c3* 2>/dev/null
echo "time_ann_rc=$RC"
exit "$RC"
