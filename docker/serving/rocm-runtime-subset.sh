#!/usr/bin/env bash
#
# Stage the ROCm runtime subset the audio server loads at run time into an
# output directory, keeping every file at its original absolute path so the
# staged tree can be copied over / into a runtime image.
#
# Usage:
#   docker/serving/rocm-runtime-subset.sh /opt/rocm <binary>... <output dir>
#
# Example:
#   docker/serving/rocm-runtime-subset.sh /opt/rocm \
#       /workspace/target/release/colcheia-audio-server /rocm-subset
#
# The output directory receives the ldd closure of each binary, the runtime
# seeds ldd does not list, and the ROCm trees the runtime reads.

set -euo pipefail

# ROCm trees the runtime reads after the libraries are loaded: the HIP
# headers, the gfx device bitcode, and the clang builtin headers.
RUNTIME_TREES=(
  include
  amdgcn/bitcode
  lib/llvm/amdgcn/bitcode
  lib/llvm/lib/clang/24
  share/hip
)

# Realpaths of the files already staged, and the same in staging order.
declare -A STAGED_REALPATHS=()
STAGED_REALPATH_ORDER=()

ROCM_ROOT=""
OUTPUT_DIR=""

# copy_with_path_preserved PATH
#   Copy PATH to $OUTPUT_DIR$PATH with its parent directories, following
#   symlinks: the staged file is the resolved target's contents at the path the
#   caller asked for. A realpath already staged is skipped, so two names for
#   one library stage once, under the first path that reached it.
copy_with_path_preserved() {
  local path=$1
  if [[ ! -e $path ]]; then
    return 0
  fi
  local real
  real=$(readlink -f -- "$path")
  if [[ -v STAGED_REALPATHS[$real] ]]; then
    return 0
  fi
  STAGED_REALPATHS[$real]=1
  STAGED_REALPATH_ORDER+=("$real")
  local dest="$OUTPUT_DIR$path"
  mkdir -p -- "$(dirname -- "$dest")"
  cp --preserve=mode,timestamps -- "$real" "$dest"
}

# resolve_shared_libraries OBJECT
#   Resolve OBJECT's shared-library dependencies with ldd and stage every
#   library ldd resolves to an absolute path. ldd alone is not enough for the
#   runtime: libamdhip64 and libhiprtc are opened by soname with dlopen at run
#   time, so they never appear in the binary's ldd output — the seeds cover
#   those, and this function also runs over each seed and each library staged
#   so far so their own dependencies are collected.
resolve_shared_libraries() {
  local object=$1
  local listing line lib
  listing=$(ldd -- "$object")
  while IFS= read -r line; do
    if [[ $line != *"=>"* ]]; then
      continue
    fi
    lib="${line#*=>}"
    lib="${lib%%(*}"
    lib="${lib#"${lib%%[![:space:]]*}"}"
    lib="${lib%"${lib##*[![:space:]]}"}"
    if [[ $lib == /* ]]; then
      copy_with_path_preserved "$lib"
    fi
  done <<< "$listing"
}

# follow_seeds BINARY... SEED...
#   Stage each object with its ldd closure in the order given (the binaries,
#   then the seeds), then one more pass over the libraries staged so far,
#   because a library's own dependencies are not in the binary's ldd output.
follow_seeds() {
  local object
  for object in "$@"; do
    copy_with_path_preserved "$object"
    resolve_shared_libraries "$object"
  done
  for object in "${STAGED_REALPATH_ORDER[@]}"; do
    resolve_shared_libraries "$object"
  done
}

# copy_runtime_trees
#   Copy each ROCm data tree to $OUTPUT_DIR$tree, symlinks kept as symlinks,
#   merging into directories the closure pass already created.
copy_runtime_trees() {
  local rel tree dest
  for rel in "${RUNTIME_TREES[@]}"; do
    tree="$ROCM_ROOT/$rel"
    dest="$OUTPUT_DIR$tree"
    mkdir -p -- "$dest"
    cp -R -P --preserve=mode,timestamps -- "$tree/." "$dest/"
  done
}

# report_result
#   Print the closure entry count and the tree count.
report_result() {
  printf 'staged %d closure entries and %d trees\n' \
    "${#STAGED_REALPATH_ORDER[@]}" "${#RUNTIME_TREES[@]}"
}

main() {
  if (( $# < 3 )); then
    printf 'usage: %s <rocm-root> <binary>... <output dir>\n' "${0##*/}" >&2
    exit 1
  fi
  ROCM_ROOT=$1
  OUTPUT_DIR=${!#}
  local binaries=("${@:2:$#-2}")
  local path
  for path in "$ROCM_ROOT" "${binaries[@]}"; do
    if [[ $path != /* ]]; then
      printf '%s: %s: expected an absolute path\n' "${0##*/}" "$path" >&2
      exit 1
    fi
  done
  local seeds=(
    "$ROCM_ROOT/lib/libamdhip64.so"
    "$ROCM_ROOT/lib/libhiprtc.so"
    "$ROCM_ROOT/bin/hipconfig"
  )
  follow_seeds "${binaries[@]}" "${seeds[@]}"
  copy_runtime_trees
  report_result
}

main "$@"
