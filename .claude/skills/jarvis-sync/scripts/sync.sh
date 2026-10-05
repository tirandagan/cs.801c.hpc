#!/usr/bin/env bash
# sync.sh - the Mac <-> JARVIS loop for the CS 810-C benchmark (jarvis-sync skill).
#
#   sync.sh push     rsync the build inputs to ~/cs801c on the login node, with BUILD_INFO
#   sync.sh build    make on the login node (compile only; the binary never runs there)
#   sync.sh all      push, then build
#   sync.sh pull     rsync jobs/logs/ and NEW results/ files back; never overwrites a local file
#   sync.sh status   squeue and the last day of sacct for the user (read-only SLURM queries)
#
# This script never submits a job. sbatch, srun, salloc, nsys and ncu are the user's
# (CLAUDE.md, "Who runs what"). The one authorized exception, jobs/validate.sbatch, is
# submitted by hand so that the authorization is visible in the transcript.
#
# Facts (ai_docs/docs/jarvis/README.md; ai_docs/tasks/005_build_midterm_benchmark.md section 19):
#   host tdagan@jarvis.stevens.edu, SSH key, VPN off campus. The remote directory ~/cs801c is
#   not a clone, so BUILD_INFO carries the commit into the binary's git_commit column. nvcc
#   needs `module load cuda12.8/toolkit`. The Makefile defaults (ARCH=sm_90,
#   MARCH=sapphirerapids) are the ones the paper's numbers are built with.
#
# Environment overrides: JARVIS_HOST, JARVIS_DIR, MAKE_ARGS (e.g. MAKE_ARGS="ARCH=sm_90").

set -euo pipefail

HOST=${JARVIS_HOST:-tdagan@jarvis.stevens.edu}
REMOTE_DIR=${JARVIS_DIR:-'~/cs801c'}
NVCC_FALLBACK=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc
MAKE_ARGS=${MAKE_ARGS:-}
SSH_OPTS=${SSH_OPTS:--o ConnectTimeout=15 -o BatchMode=yes}   # fail fast; never prompt for a password

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

commit_tag() {
    # Mirrors the Makefile: short HEAD, "-dirty" when a build input is modified or untracked.
    local head dirty
    head=$(git rev-parse --short HEAD)
    dirty=$(git status --porcelain -- Makefile src include | head -1)
    printf '%s%s' "$head" "${dirty:+-dirty}"
}

do_push() {
    local tag info
    tag=$(commit_tag)
    info=$(mktemp)
    printf 'git=%s\npushed=%s\n' "$tag" "$(date -Iseconds)" > "$info"
    echo "push: ${ROOT} -> ${HOST}:${REMOTE_DIR}  (git=${tag})"
    case "$tag" in
        *-dirty)
            echo "push: WARNING the tree is dirty. A binary built from it stamps git_commit=${tag}."
            echo "      Fine for a compile check. The measurement jobs (C0, C1, C2) need a committed"
            echo "      tree (Task 005 section 19): commit, then push and build again." ;;
    esac
    rsync -az -e "ssh $SSH_OPTS" -R --exclude 'logs/' \
        Makefile include src jobs results/offline/golden_codes_cliprange.bin \
        "${HOST}:${REMOTE_DIR}/"
    rsync -az -e "ssh $SSH_OPTS" "$info" "${HOST}:${REMOTE_DIR}/BUILD_INFO"
    rm -f "$info"
    echo "push: done"
}

do_build() {
    local out warnings
    out=$(mktemp)
    echo "build: ${HOST}:${REMOTE_DIR}  make ${MAKE_ARGS}"
    # `module` is a shell function on the login node. A non-interactive shell may not have it,
    # so fall back to the toolkit's absolute path; both forms build the same flag set.
    if ! ssh $SSH_OPTS "$HOST" "cd ${REMOTE_DIR} && module load cuda12.8/toolkit && make ${MAKE_ARGS}" >"$out" 2>&1; then
        if grep -q 'module: command not found' "$out"; then
            echo "build: 'module' unavailable over ssh; using NVCC=${NVCC_FALLBACK}"
            if ! ssh $SSH_OPTS "$HOST" "cd ${REMOTE_DIR} && make ${MAKE_ARGS} NVCC=${NVCC_FALLBACK}" >"$out" 2>&1; then
                cat "$out"; rm -f "$out"
                echo "build: FAILED"; exit 1
            fi
        else
            cat "$out"; rm -f "$out"
            echo "build: FAILED"; exit 1
        fi
    fi
    cat "$out"
    warnings=$(grep -c -i 'warning' "$out" || true)
    rm -f "$out"
    echo "build: warnings=${warnings}  (the criterion is zero)"
    ssh $SSH_OPTS "$HOST" "cd ${REMOTE_DIR} && cat build/build_info.h && sha256sum bin/vecsim bin/device_probe"
}

do_pull() {
    mkdir -p jobs/logs results/logs
    echo "pull: jobs/logs/"
    rsync -az -e "ssh $SSH_OPTS" "${HOST}:${REMOTE_DIR}/jobs/logs/" jobs/logs/
    echo "pull: results/ (new files only: results are immutable lab records, nothing local is overwritten)"
    rsync -az -e "ssh $SSH_OPTS" --ignore-existing --exclude 'offline/' "${HOST}:${REMOTE_DIR}/results/" results/
    echo "pull: changes under results/ and jobs/logs/ as git sees them:"
    git status --short results/ jobs/logs/ | sed 's/^/  /'
    echo "pull: done. Next: the results-ingest skill for a results file; read jobs/logs/validate-<job>.out for a validate job."
}

do_status() {
    ssh $SSH_OPTS "$HOST" "squeue -u \$USER -o '%.10i %.14j %.12P %.8T %.10M %.6D %R'; echo; \
        sacct -u \$USER -S \$(date -d '1 day ago' +%F) -o JobID,JobName%20,Partition,State,Elapsed,ExitCode 2>/dev/null | head -30"
}

case "${1:-}" in
    push)   do_push ;;
    build)  do_build ;;
    all)    do_push; do_build ;;
    pull)   do_pull ;;
    status) do_status ;;
    *)      usage ;;
esac
