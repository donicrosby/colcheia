"""The candidate image's ROCm userspace facts, shared by every script that
starts a candidate container."""

# The candidate image at its pinned digest (sha256:f1c38750…) keeps its HIP
# 7.13 runtime under this directory, outside the loader cache, with
# LD_LIBRARY_PATH empty in the image, so every candidate container command
# exports it and the loader resolves the image's own userspace. Verified in
# the image at the digest, 2026-12-09.
ROCM_CORE_LIB = "/opt/rocm/core-7.13/lib"

# The userspace version read inside the running candidate container, in the
# environment the container was started with: the recorded version is the
# first dash-separated field of the reported line (7.13.26183 for the image
# at the pinned digest), and the whole line goes to the run's raw stream.
HIP_VERSION_COMMAND = ("hipconfig", "--version")
