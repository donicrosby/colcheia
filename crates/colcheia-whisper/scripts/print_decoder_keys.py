#!/usr/bin/env python3
"""Print decoder tensor names from the safetensors header only."""

import json
import struct
import sys
from pathlib import Path


def decoder_keys(checkpoint: Path) -> list[str]:
    with checkpoint.open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
    return sorted(
        name
        for name, value in header.items()
        if name.startswith("model.decoder.") and isinstance(value, dict) and "shape" in value
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <model.safetensors>")
    for name in decoder_keys(Path(sys.argv[1])):
        print(name)


if __name__ == "__main__":
    main()
