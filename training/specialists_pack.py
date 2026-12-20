# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copy heads-up specialists into a bot folder as models/hu/specialists/ (bot.TransformerBot).

    python training/specialists_pack.py <run dir> <mapping.json> <bot dir>

<mapping.json> maps an opponent's display name to a policy file, absolute or relative to the run
folder, for example {"Some Bot": "3f2a1b4c/policy/policy_0100.npz"}. Every file must have the same
weight names, shapes and model size as <bot dir>/models/hu/policy.npz, and is checked before
anything is written. The script then replaces models/hu/specialists/ with index.json (display name
to file name, names stripped of surrounding whitespace) and the files, each named by the first 12
hex digits of its SHA-256.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def _shapes(path):
    with np.load(path, allow_pickle=False) as data:
        out = {}
        for k in data.files:
            v = data[k]
            if k.startswith("cfg_"):
                out[k] = ("cfg", v.tolist())
            else:
                if v.dtype.kind == "f" and not np.isfinite(v).all():
                    raise ValueError(f"{path}: {k} holds non-finite values")
                out[k] = (v.shape, None)
        return out


def pack(run, mapping, bot):
    """Write <bot>/models/hu/specialists/ from `mapping` {display name: policy file}; returns the index."""
    run, bot = Path(run), Path(bot)
    hu = bot / "models" / "hu"
    base = _shapes(hu / "policy.npz")
    index, sources = {}, {}
    for name, src in mapping.items():
        key = str(name).strip()
        if not key or key in index:
            raise ValueError(f"empty or repeated display name {name!r}")
        path = Path(src) if Path(src).is_absolute() else run / src
        if _shapes(path) != base:
            raise ValueError(f"{path}: weight names, shapes or cfg_ settings differ from {hu / 'policy.npz'}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        file = digest[:12] + ".npz"
        if sources.get(file, (digest,))[0] != digest:
            raise ValueError(f"two files share the name {file}")
        index[key], sources[file] = file, (digest, path)
    out = hu / "specialists"
    tmp = hu / "specialists.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for file, (_, path) in sources.items():
        shutil.copyfile(path, tmp / file)
    (tmp / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="specialists run folder; relative policy paths start here")
    ap.add_argument("mapping", help="JSON file {display name: policy .npz}")
    ap.add_argument("bot", help="bot folder holding models/hu/policy.npz")
    args = ap.parse_args()
    mapping = json.loads(Path(args.mapping).read_text())
    if not isinstance(mapping, dict):
        sys.exit("the mapping must be a JSON object")
    index = pack(args.run, mapping, args.bot)
    out = Path(args.bot) / "models" / "hu" / "specialists"
    mb = sum(f.stat().st_size for f in out.glob("*.npz")) / 1e6
    print(f"{len(index)} names, {len(set(index.values()))} files, {mb:.1f} MB in {out}")


if __name__ == "__main__":
    main()
