#!/usr/bin/env bash
# Runs the Rust tests once on each processor path that this x86-64 Linux computer has: plain, AVX2 and AVX-512.
# One build serves them all: the feature `test-isa` lets FIXREG_TEST_ISA choose the path (max_isa in
# crates/fixreg-core/src/par.rs). Exits 1 if a path fails, after running them all.
# Usage: scripts/test-paths.sh [cargo test args...]
set -euo pipefail
cd "$(dirname "$0")/.."

# Without link-time optimization, which takes hours for these 30 programs.
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16

has() { # flag...: the processor has all of them
  local flag
  for flag in "$@"; do grep -qw "$flag" /proc/cpuinfo || return 1; done
}
paths="plain"
if has avx2 fma; then paths="$paths avx2"; fi
if has avx512f avx512dq avx512vl; then
  paths="$paths avx512"
else
  echo "${GITHUB_ACTIONS:+::warning::}This computer has no AVX-512, so that path was not tested."
fi

failed=""
for isa in $paths; do
  echo "== processor path: $isa"
  FIXREG_TEST_ISA=$isa cargo test --workspace --release --no-fail-fast --exclude fixreg-py --features test-isa "$@" || failed="$failed $isa"
done
if [ -n "$failed" ]; then
  echo "failed on:$failed" >&2
  exit 1
fi
echo "passed on: $paths"
