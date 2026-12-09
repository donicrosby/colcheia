"""The candidate image's ROCm userspace facts, shared by every script that
starts a candidate container: the image carries two HIP 7.13 builds, the
engine loads the one the loader path points into, and the hipconfig the
container's PATH resolves reports the other — so the version read is the
loader-path toolkit's own program, addressed by path, never the bare name
the PATH resolves."""

from pathlib import Path

# The candidate image at its pinned digest (sha256:f1c38750…) keeps its HIP
# 7.13 runtime under this directory, outside the loader cache, with
# LD_LIBRARY_PATH empty in the image, so every candidate container command
# exports it and the loader resolves the image's own userspace. Verified in
# the image at the digest, 2026-12-09.
ROCM_CORE_LIB = "/opt/rocm/core-7.13/lib"

# The image carries two HIP 7.13 builds: the engine loads the one the loader
# path points into, and the hipconfig the container's PATH resolves — the
# Python SDK's console script — reports the other, the build the image's
# torch loads. The userspace version read inside the running candidate
# container is the loader-path toolkit's own program, derived from the
# loader-path constant's prefix, never a bare name the PATH resolves. The
# recorded version is the first dash-separated field of the reported line
# (7.13.99004 for the image at the pinned digest), and the whole line goes
# to the run's raw stream. Verified in the image at the digest, 2026-12-09.
HIP_VERSION_COMMAND = (str(Path(ROCM_CORE_LIB).parent / "bin/hipconfig"), "--version")
