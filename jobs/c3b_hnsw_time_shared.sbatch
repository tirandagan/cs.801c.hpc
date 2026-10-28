#!/bin/bash
#SBATCH --job-name=vecsim-c3b
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

# c3b_hnsw_time_shared.sbatch - job C3b: the fallback of job C3, H8's FAISS indexes
# timed on one core of a gpu-h100sxm node, without a GPU and on a node other jobs share
# (spec v4 §17 and the predictions file, section 9, both amended 2026-10-27).
#
# Why it exists. On 2026-10-27 every H100 of both GPU partitions was allocated and job
# C3 (1216040: a whole node and one GPU) had no start estimate before the IWBDR-6
# deadline. C3b asks for 16 cores and no GPU, so it fits beside the running jobs. It
# keeps the node type, so the CPU is the Xeon of job C1's node, but not its isolation:
# other jobs may load the node's memory system while it runs. Every number it gives is
# labelled that way. Which run judges H8 (c) is registered in the predictions file,
# section 9 (2026-10-27): C3 if it completes by 2026-10-29 18:00 EDT, otherwise C3b.
#
# It is job C3's script with four changes: no --gres and 16 cores; the binding picks
# the NUMA node holding most of the allocated cores (there is no GPU to place beside);
# the files are of kind c3b (results/<stamp>_c3b{hnsw,acc,cal}_h100.csv and
# results/<stamp>_c3bhnsw_h100.json); and the node's tenants and load are logged
# before and after.
#
# Submitted from ~/cs801c on the login node, naming the C3 job it stands behind:
#     sbatch --export=ALL,C3_PRIMARY_JOB=<C3's job id> jobs/c3b_hnsw_time_shared.sbatch
# under the same NOT BEFORE conditions as jobs/c3_hnsw_time.sbatch.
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

# Stand down if the registered run C3 got a node first (the author, 2026-10-27:
# "cancel it if it's still queued when C3 starts"). C3's job id comes from the
# submission: sbatch --export=ALL,C3_PRIMARY_JOB=<id>. If C3 was cancelled or
# failed, C3b runs: it is the fallback.
section primary
if [ -n "$C3_PRIMARY_JOB" ]; then
    PRIMARY_STATE=$(sacct -j "$C3_PRIMARY_JOB" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
    echo "c3_primary_job=$C3_PRIMARY_JOB state=${PRIMARY_STATE:-unknown}"
    case "$PRIMARY_STATE" in
        RUNNING*|COMPLETING*|COMPLETED*)
            echo "C3 started first: C3b stands down and measures nothing."
            exit 0 ;;
    esac
else
    echo "c3_primary_job=unset (no stand-down check)"
fi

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
ALLOWED=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
echo "cpus_allowed=$ALLOWED"
lscpu | grep -E '^NUMA node[0-9]+ CPU' || true
# NUMA node of every allowed core; the node holding most of them is used.
declare -A ON_NODE
for c in $(expand_cpulist "$ALLOWED"); do
    n=$(lscpu -p=CPU,NODE | awk -F, -v c="$c" '$1 == c { print $2 }')
    ON_NODE[$n]+="${ON_NODE[$n]:+,}$c"
done
NODE=-1; LOCAL_CPUS=""; BEST=0
for n in "${!ON_NODE[@]}"; do
    count=$(echo "${ON_NODE[$n]}" | tr ',' '\n' | grep -c .)
    echo "numa_node=$n allowed_cores=${ON_NODE[$n]} count=$count"
    if [ "$count" -gt "$BEST" ]; then BEST=$count; NODE=$n; LOCAL_CPUS=${ON_NODE[$n]}; fi
done

section tenants
uptime
squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M %l"
top -b -n 1 | head -20

# Bind to the allocated cores of one NUMA node and keep the index's memory there.
section binding
if [ -z "$LOCAL_CPUS" ] || ! [ "$NODE" -ge 0 ] 2>/dev/null; then
    echo "FATAL: no NUMA node could be read for the allocated cores ($ALLOWED)."
    exit 3
fi
# The last of them: core 0 of a node carries most housekeeping and interrupts.
SEARCH_CPU=${LOCAL_CPUS##*,}
BIND="numactl --physcpubind=$LOCAL_CPUS --membind=$NODE"
if ! command -v numactl >/dev/null || ! $BIND true; then
    echo "WARNING: '$BIND' is not usable here; falling back to taskset (CPU binding only)"
    BIND="taskset -c $LOCAL_CPUS"
    $BIND true || { echo "FATAL: '$BIND' failed"; exit 3; }
fi
N_LOCAL=$(echo "$LOCAL_CPUS" | tr ',' '\n' | grep -c .)
echo "bind_command=$BIND"
echo "cores_on_numa_node_$NODE=$N_LOCAL of $SLURM_CPUS_PER_TASK allocated"
echo "search_cpu=$SEARCH_CPU"

# One controlled configuration: log, then clear, what sbatch copied in from the
# login shell that could change threads, binding, the SIMD level or imports.
section environment
env | grep -E '^(OMP_|GOMP_|KMP_|OPENBLAS|MKL_|FAISS_|PYTHON)' || echo "none set"
unset OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND OMP_WAIT_POLICY GOMP_CPU_AFFINITY \
      OPENBLAS_NUM_THREADS MKL_NUM_THREADS FAISS_OPT_LEVEL PYTHONPATH PYTHONHOME
export OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
export C3_BIND="$BIND" C3_MEMBIND_NODE="$NODE" C3_MODE="shared node, no GPU allocated (job C3b)"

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
$BIND $PY -E -m analysis.time_ann --rows 1000000 --stamp "$STAMP" --kind c3b \
    --search-cpu "$SEARCH_CPU" --out-dir results --require-clean
RC=$?

section core_after
core_report

section tenants_after
uptime
squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M %l"

section exit
uptime
ls -la results/"${STAMP}"_c3b* 2>/dev/null
echo "time_ann_rc=$RC"
exit "$RC"
