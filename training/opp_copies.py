# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copy network for the opponent model's simulated opponents (`train_opponent.py --mix copies`).

The opponent model holds out whole real bots (`train_opponent.real_splits`) to test reads
and replies on bots it never saw. Copies of recorded bots (`field/clone_bot.py`) join its
simulated opponents, so the copy network they come from must not have seen those bots either.

    exclude  chipzen_clone.py rows (<clone dir>/data.npz) without any decision of the bots
             held out by the real-data split of `--real` -> <out>/data.npz and
             <out>/excluded.json (bot ids and names). Then train the copies with
             `python training/chipzen_clone.py train --out <out>`.
    check    the bots held out by a real.npz split are the ones in excluded.json; exit 1 if
             not (a job runs this before generating data with the copies)

Bots are matched by id through the replay manifest; names in the real-data rows come from
the same manifest.

    python -I training/opp_copies.py exclude --clone-dir runs/chipzen_clone_x \\
        --real runs/opp1d/real.npz --manifest runs/chipzen_top_cards/manifest.json --out runs/opp1d_copies
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def heldout_names(real_path, seed, n_hold):
    """Names of the whole bots the real-data split holds out (as train_opponent.py and
    opponent_compare.py compute it)."""
    from training.train_opponent import Groups, real_splits
    z = np.load(real_path, allow_pickle=False)
    rows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
    hands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    info = json.loads(str(z["info"]))
    _, hold = real_splits(Groups(rows, hands), info, seed, n_hold)
    return sorted(info["bots"][h] for h in hold)


def manifest_names(path):
    man = json.loads(Path(path).read_text())
    names = {b: t["name"] for b, t in man["targets"].items()}
    for m in man["matches"].values():
        for _seat, bid, name, _net in m["players"]:
            names.setdefault(bid, name)
    return names


def cmd_exclude(args):
    held = heldout_names(args.real, args.real_seed, args.real_holdout_bots)
    names = manifest_names(args.manifest)
    ids = sorted(b for b, n in names.items() if n in set(held))
    d = np.load(Path(args.clone_dir) / "data.npz", allow_pickle=False)
    info = json.loads(str(d["info"]))
    drop_idx = [i for i, b in enumerate(info["bots"]) if b in set(ids)]
    keep = ~np.isin(d["bot"], drop_idx)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "data.npz", **{k: d[k][keep] for k in d.files if k != "info"}, info=d["info"])
    rec = {"real_seed": args.real_seed, "real_holdout_bots": args.real_holdout_bots, "heldout_names": held,
           "excluded_ids": ids, "rows_before": int(len(keep)), "rows_after": int(keep.sum()),
           "rows_by_bot": {names.get(info["bots"][i], "?"): int((d["bot"] == i).sum()) for i in drop_idx}}
    (out / "excluded.json").write_text(json.dumps(rec, indent=1))
    print(f"held-out bots {len(held)}, ids {len(ids)}; rows {rec['rows_before']} -> {rec['rows_after']}")


def cmd_check(args):
    held = heldout_names(args.real, args.real_seed, args.real_holdout_bots)
    rec = json.loads(Path(args.excluded).read_text())
    if sorted(rec["heldout_names"]) != held:
        print(f"mismatch: real split holds out {len(held)} bots, the copy network excluded "
              f"{len(rec['heldout_names'])}; {len(set(held) - set(rec['heldout_names']))} not excluded")
        sys.exit(1)
    print(f"ok: the copy network excludes all {len(held)} held-out real bots")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("exclude", "check"):
        p = sub.add_parser(name)
        p.add_argument("--real", required=True, help="chipzen_real.py output")
        p.add_argument("--real-seed", type=int, default=4200)
        p.add_argument("--real-holdout-bots", type=int, default=8)
    e = sub.choices["exclude"]
    e.add_argument("--clone-dir", required=True, help="a chipzen_clone.py build folder (data.npz)")
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", required=True)
    sub.choices["check"].add_argument("--excluded", required=True)
    args = ap.parse_args()
    {"exclude": cmd_exclude, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
