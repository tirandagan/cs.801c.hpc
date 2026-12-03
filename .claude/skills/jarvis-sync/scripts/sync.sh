#!/usr/bin/env bash
# sync.sh - the Mac <-> JARVIS loop for the CS 810-C benchmark (jarvis-sync skill).
#
#   sync.sh push     rsync the build inputs to ~/cs801c on the login node, with BUILD_INFO
#   sync.sh build    make on the login node (compile only; the binary never runs there)
#   sync.sh all      push, then build
#   sync.sh pull     rsync jobs/logs/ and NEW results/ files back; never overwrites a local file
#   sync.sh status   squeue and the last day of sacct for the user (read-only SLURM queries)
#   sync.sh push-analysis  rsync analysis/, data/shards/ and the oracle files for job C3, with
#                          ANALYSIS_INFO (the analysis commit, "-dirty" when uncommitted)
#   sync.sh setup-python   standalone Python 3.12.9 (sha256-checked) and a venv with the exact
#                          wheels of analysis/uv.lock (pip --require-hashes), then an import check
#
# This script never submits a job. sbatch, srun, salloc, nsys and ncu are the user's
# (CLAUDE.md, "Who runs what"). The one authorized exception, jobs/validate.sbatch, is
# submitted by hand so that the authorization is visible in the transcript.
#
# Facts (docs/jarvis/README.md; docs/tasks/005_build_midterm_benchmark.md section 19):
#   host tdagan@jarvis.stevens.edu, SSH key, VPN off campus. The remote directory ~/cs801c is
#   not a clone, so BUILD_INFO carries the commit into the binary's git_commit column. nvcc
#   needs `module load cuda12.8/toolkit`. The Makefile defaults (ARCH=sm_90,
#   MARCH=sapphirerapids) are the ones the paper's numbers are built with.
#
# Environment overrides: JARVIS_HOST, JARVIS_DIR, MAKE_ARGS (e.g. MAKE_ARGS="ARCH=sm_90").

set -euo pipefail

# The user is whoever ran `jarvis.sh setup` (~/.jarvis.conf, JARVIS_USER); tdagan is the author.
_u=${JARVIS_USER:-$(sed -n 's/^JARVIS_USER=//p' "$HOME/.jarvis.conf" 2>/dev/null | head -1)}
HOST=${JARVIS_HOST:-${_u:-tdagan}@jarvis.stevens.edu}
REMOTE_DIR=${JARVIS_DIR:-'~/cs801c'}
NVCC_FALLBACK=/cm/shared/apps/cuda12.8/toolkit/12.8.1/bin/nvcc
MAKE_ARGS=${MAKE_ARGS:-}
SSH_OPTS=${SSH_OPTS:--o ConnectTimeout=15 -o BatchMode=yes}   # fail fast; never prompt for a password

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"

usage() {
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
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

# What job C3 reads besides the corpus shards: the code, the job script, its inputs.
C3_TRACKED="analysis jobs/c3_hnsw_time.sbatch jobs/c3b_hnsw_time_shared.sbatch docs/spec results/offline/query_sample.json results/offline/oracle_rows1000000_top100.npz results/offline/oracle_rows1000000_top100.json"

analysis_tag() {
    # "-dirty" when the code, the job script, the spec and predictions, or an input is
    # uncommitted: the predictions must be committed before the job they judge.
    local head dirty
    head=$(git rev-parse --short HEAD)
    dirty=$(git status --porcelain -- $C3_TRACKED | head -1)
    printf '%s%s' "$head" "${dirty:+-dirty}"
}

do_push_analysis() {
    local tag info req sums
    tag=$(analysis_tag)
    info=$(mktemp); req=$(mktemp); sums=$(mktemp)
    printf 'git=%s\npushed=%s\n' "$tag" "$(date -Iseconds)" > "$info"
    echo "push-analysis: analysis/, data/shards/, oracle files -> ${HOST}:${REMOTE_DIR}  (git=${tag})"
    case "$tag" in
        *-dirty)
            echo "push-analysis: WARNING uncommitted changes under: $C3_TRACKED"
            echo "               Job C3 refuses to run on them: commit, then push-analysis again." ;;
    esac
    # The old stamp goes first, so that a failed push never leaves new files under it.
    ssh $SSH_OPTS "$HOST" "rm -f ${REMOTE_DIR}/ANALYSIS_INFO ${REMOTE_DIR}/ANALYSIS_SHA256"
    rsync -az --delete -e "ssh $SSH_OPTS" -R \
        --exclude '.venv/' --exclude '__pycache__/' --exclude '.mypy_cache/' --exclude '.ruff_cache/' \
        analysis "${HOST}:${REMOTE_DIR}/"
    rsync -az -e "ssh $SSH_OPTS" -R \
        jobs/c3_hnsw_time.sbatch jobs/c3b_hnsw_time_shared.sbatch results/offline/query_sample.json \
        results/offline/oracle_rows1000000_top100.npz results/offline/oracle_rows1000000_top100.json \
        "${HOST}:${REMOTE_DIR}/"
    # 5.7 GB once; later pushes send only what changed. --partial resumes a broken transfer.
    rsync -a --partial -e "ssh $SSH_OPTS" -R data/shards "${HOST}:${REMOTE_DIR}/"
    export_requirements "$req"
    rsync -az -e "ssh $SSH_OPTS" "$req" "${HOST}:${REMOTE_DIR}/analysis/requirements-jarvis.txt"
    # The job checks every pushed file against this list (sha256sum -c).
    shasum -a 256 analysis/*.py analysis/pyproject.toml analysis/uv.lock \
        jobs/c3_hnsw_time.sbatch jobs/c3b_hnsw_time_shared.sbatch \
        results/offline/query_sample.json results/offline/oracle_rows1000000_top100.npz \
        results/offline/oracle_rows1000000_top100.json data/shards/manifest.json > "$sums"
    printf '%s  analysis/requirements-jarvis.txt\n' "$(shasum -a 256 "$req" | cut -c1-64)" >> "$sums"
    rsync -az -e "ssh $SSH_OPTS" "$sums" "${HOST}:${REMOTE_DIR}/ANALYSIS_SHA256"
    rsync -az -e "ssh $SSH_OPTS" "$info" "${HOST}:${REMOTE_DIR}/ANALYSIS_INFO"
    rm -f "$info" "$req" "$sums"
    echo "push-analysis: done"
}

# Python on JARVIS without uv: uv 0.6.6 hung on the GPFS home (2026-10-27; its extraction thread
# blocked and the process could not be killed), while curl, tar and pip work. So the interpreter is
# the standalone build uv itself would install, checked against its published sha256, and the
# packages are the exact versions and hashes of analysis/uv.lock, installed by pip.
PBS_URL='https://github.com/astral-sh/python-build-standalone/releases/download/20250311/cpython-3.12.9%2B20250311-x86_64-unknown-linux-gnu-install_only.tar.gz'
PY_HOME='$HOME/.local/cpython-3.12.9'

export_requirements() {
    # The lock's runtime packages, with hashes, for pip --require-hashes on JARVIS.
    local out=$1
    uv export --project analysis --frozen --no-dev --no-emit-project --format requirements-txt -o "$out" >/dev/null
}

do_setup_python() {
    # Login node: downloads and unpacks into $HOME, installs wheels only (--only-binary),
    # never edits the shell profile, compiles nothing.
    local req
    req=$(mktemp)
    export_requirements "$req"
    rsync -az -e "ssh $SSH_OPTS" "$req" "${HOST}:${REMOTE_DIR}/analysis/requirements-jarvis.txt"
    rm -f "$req"
    ssh $SSH_OPTS "$HOST" "set -e
        if [ ! -x ${PY_HOME}/bin/python3.12 ]; then
            tmp=\$(mktemp -d)
            curl -sSLf -m 300 -o \$tmp/py.tgz '${PBS_URL}'
            curl -sSLf -m 60 -o \$tmp/py.sha '${PBS_URL}.sha256'
            [ \"\$(cut -c1-64 \$tmp/py.sha)\" = \"\$(sha256sum \$tmp/py.tgz | cut -c1-64)\" ] || { echo 'checksum mismatch'; exit 1; }
            mkdir -p ${PY_HOME} && tar -xzf \$tmp/py.tgz -C ${PY_HOME} --strip-components=1
            rm -rf \$tmp
        fi
        cd ${REMOTE_DIR}
        [ -x analysis/.venv/bin/python ] || ${PY_HOME}/bin/python3.12 -m venv analysis/.venv
        analysis/.venv/bin/python -m pip install --quiet --disable-pip-version-check --no-deps \\
            --require-hashes --only-binary :all: -r analysis/requirements-jarvis.txt
        analysis/.venv/bin/python -c 'import sys, numpy, faiss; print(\"python\", sys.version.split()[0], \"numpy\", numpy.__version__, \"faiss\", faiss.__version__); print(\"faiss_compile_options\", faiss.get_compile_options())'"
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
    push-analysis) do_push_analysis ;;
    setup-python)  do_setup_python ;;
    *)      usage ;;
esac
