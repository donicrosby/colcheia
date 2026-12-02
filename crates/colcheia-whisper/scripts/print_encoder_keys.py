#!/usr/bin/env python3
"""Print encoder tensor names from a safetensors header without reading tensor data."""

import json
import struct
import sys
from pathlib import Path


def encoder_keys(checkpoint: Path) -> list[str]:
    with checkpoint.open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
    return sorted(name for name in header if name.startswith("model.encoder."))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <model.safetensors>")
    for name in encoder_keys(Path(sys.argv[1])):
        print(name)


if __name__ == "__main__":
    main()
