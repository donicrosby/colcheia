#!/usr/bin/env python3
"""Print decoder tensor names from the safetensors header only."""

import json
import struct
import sys
from pathlib import Path


def decoder_keys(checkpoint: Path, prefix: str = "model.decoder.") -> list[str]:
    with checkpoint.open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
    return sorted(
        name
        for name, value in header.items()
        if isinstance(value, dict) and "shape" in value and name.startswith(prefix)
    )


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(f"usage: {sys.argv[0]} <model.safetensors> [prefix]")
    prefix = sys.argv[2] if len(sys.argv) == 3 else "model.decoder."
    for name in decoder_keys(Path(sys.argv[1]), prefix):
        print(name)


if __name__ == "__main__":
    main()
