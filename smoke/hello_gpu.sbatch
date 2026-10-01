#!/bin/bash
#SBATCH --job-name=hello_gpu
#SBATCH --partition=gpu-h100sxm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding  # CPUs must be local to the allocated GPU (NUMA)
#SBATCH --time=00:05:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

set -o pipefail
module load cuda12.8/toolkit
section() { echo; echo "=== $1 ==="; }
Q='--format=csv'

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
cat BUILD_INFO
sha256sum hello_gpu.cu bin/hello_gpu

section limits
echo "ulimit_l=$(ulimit -l)"
df -h /local 2>/dev/null || echo "/local: not present"
free -g

section gpu_static
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version,vbios_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,compute_mode,persistence_mode,mig.mode.current $Q

section topology
nvidia-smi topo -m
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f')
echo "gpu_local_cpulist=$(cat /sys/bus/pci/devices/${BUS:4}/local_cpulist 2>/dev/null || echo unknown)"
echo "gpu_numa_node=$(cat /sys/bus/pci/devices/${BUS:4}/numa_node 2>/dev/null || echo unknown)"

section tenants
uptime
squeue -w "$SLURMD_NODENAME" -o "%i %u %C %b %T %M"
nvidia-smi --query-compute-apps=pid,process_name,used_memory $Q

section gpu_before
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory,clocks_throttle_reasons.active $Q

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks_throttle_reasons.active \
           $Q -lms 250 > logs/gpu-telemetry-$SLURM_JOB_ID.csv &
SAMPLER=$!

section run
srun ./bin/hello_gpu logs/hello_gpu-$SLURM_JOB_ID.csv
RC=$?
kill $SAMPLER 2>/dev/null
wait $SAMPLER 2>/dev/null

section gpu_after
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active $Q

section sanitizer
if command -v compute-sanitizer >/dev/null; then
    srun compute-sanitizer --tool memcheck --error-exitcode 99 ./bin/hello_gpu /dev/null --quick
    SAN_RC=$?
else
    echo "compute-sanitizer not found on PATH"
    SAN_RC=0
fi

section exit
echo "hello_gpu_rc=$RC sanitizer_rc=$SAN_RC"
[ "$RC" -ne 0 ] && exit "$RC"
exit "$SAN_RC"
