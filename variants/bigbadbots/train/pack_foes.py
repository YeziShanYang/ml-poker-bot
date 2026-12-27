# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Packs networks into the look-ahead's opponent models, ``b3/foes.bin``.

    python train/pack_foes.py bot/b3/foes.bin run/net.bin talos.bin ...
    python train/pack_foes.py --unpack bot/b3/foes.bin foes/     # foes/0.bin, 1.bin, ... for ppo

Weights are kept as signed 8-bit steps with one step size per row, which is a
quarter of the size and leaves the copies' choices as they were. Needs numpy.
"""

import sys
from pathlib import Path

import numpy as np

MAGIC_IN, MAGIC_OUT, OUTPUTS = 0x42334E31, 0x42334631, 11


def unpack(path: str, folder: str) -> None:
    raw = Path(path).read_bytes()
    magic, n, h1, h2, count = np.frombuffer(raw, "<i4", 5)
    assert magic == MAGIC_OUT, path
    Path(folder).mkdir(parents=True, exist_ok=True)
    at = 20
    for i in range(count):
        out = [np.array([MAGIC_IN, n, h1, h2], "<i4").tobytes()]
        for rows, cols in ((n + 1, h1), (h1 + 1, h2), (h2 + 1, OUTPUTS)):
            for _ in range(rows):
                step = np.frombuffer(raw, "<f4", 1, at)[0]
                out.append((step * np.frombuffer(raw, "i1", cols, at + 4)).astype("<f4").tobytes())
                at += 4 + cols
        (Path(folder) / f"{i}.bin").write_bytes(b"".join(out))


def main() -> None:
    if sys.argv[1] == "--unpack":
        return unpack(*sys.argv[2:4])
    out, paths = sys.argv[1], sys.argv[2:]
    body, shape = [], None
    for path in paths:
        raw = open(path, "rb").read()
        magic, n, h1, h2 = np.frombuffer(raw, "<i4", 4)
        assert magic == MAGIC_IN and shape in (None, (n, h1, h2)), path
        shape = (n, h1, h2)
        w = np.frombuffer(raw, "<f4", offset=16)
        at = 0
        for rows, cols in ((n + 1, h1), (h1 + 1, h2), (h2 + 1, OUTPUTS)):
            for row in w[at : at + rows * cols].reshape(rows, cols):
                step = np.float32(max(np.abs(row).max(), 1e-12) / 127)
                body += [step.tobytes(), np.clip(np.rint(row / step), -127, 127).astype("i1").tobytes()]
            at += rows * cols
        assert at == len(w), path
    with open(out, "wb") as f:
        f.write(np.array([MAGIC_OUT, *shape, len(paths)], "<i4").tobytes() + b"".join(body))


if __name__ == "__main__":
    main()
