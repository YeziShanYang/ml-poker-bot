# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Recorded heads-up matches from a browser download, a folder of replays or single replay files.

    python -I analysis/replays.py chipzen_matches.jsonl.gz <folder>    # unpack a download into a replay folder

`load` takes any mix of

- a download of `analysis/download_matches.js` (.jsonl.gz or .jsonl: a header line, then one match a line);
- a replay folder: `manifest.json` and one `<match id>.json.gz` a match;
- a replay as Chipzen serves it (.json or .json.gz).

Luck needs both players' cards in every hand, which Chipzen shows to signed-in users. Replays are untrusted: run
everything here with `python -I`.
"""

import argparse
import gzip
import json
import multiprocessing as mp
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(HOLDEM / "bot"), str(HOLDEM)) if p not in sys.path]

from analysis import match_luck as ml  # noqa: E402

ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
DECIDED = 0.02  # the recorded hands must lead to the result within this share of the chips


def about(match, replay):
    """Manifest entry of a match: when, what kind, and [seat, bot id, name, net chips] for each player."""
    meta = replay["metadata"]
    named = lambda p: p.get("name") or p.get("bot_name") or p.get("display_name")  # noqa: E731
    people = match.get("participants") or match.get("players") or []
    seated = {int(p["seat"]): p for p in people if p.get("seat") is not None}
    ids = {named(p): p.get("bot_id") for p in people}
    net = {int(p["seat"]): p.get("net_chips") for p in meta.get("final_result") or []}
    players = []
    for p in meta["players"]:
        s = int(p["seat"])
        q = seated.get(s) if len(seated) == len(meta["players"]) else None
        players.append([s, (q or {}).get("bot_id") or ids.get(p["name"]), p["name"], net.get(s)])
    return {"completed_at": match.get("ended_at") or match.get("completed_at") or meta.get("start_time"), "seats": len(players),
            "match_type": match.get("match_type") or "unknown", "series": match.get("series_id"), "players": players}


def _open(path):
    """Text of a file, gzipped or not (some browsers unpack a download and keep its name)."""
    with open(path, "rb") as f:
        packed = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if packed else open(path)


def unpack(download, folder):
    """Write a browser download as a replay folder, our bot's logs beside the replays; returns the number of matches."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    matches = {}
    with _open(download) as f:
        json.loads(f.readline())
        for line in f:
            x = json.loads(line)
            if not ID.fullmatch(str(x["id"])) or not x["replay"].get("hands"):
                continue
            matches[x["id"]] = about(x["match"], x["replay"])
            with gzip.open(folder / f"{x['id']}.json.gz", "wt") as g:
                json.dump(x["replay"], g)
            if x.get("log"):  # what our own bot printed and how long it took, as Chipzen parsed it
                (folder / f"{x['id']}.log.json").write_text(json.dumps(x["log"]))
    (folder / "manifest.json").write_text(json.dumps({"targets": {}, "matches": matches}))
    return len(matches)


def _read(job):
    """One match: who, when, result, records of its hands and their luck, or why there is no luck."""
    from training.chipzen_clone import parse_match
    path, v, seed = job
    name, temp = Path(path).name.split(".")[0], None
    if v is None:
        with _open(path) as f:
            replay = json.load(f)
        v = about({}, replay)
        if len(v["players"]) == 2 and not str(path).endswith(".gz"):
            with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as t:
                t.write(gzip.compress(json.dumps(replay).encode()))
            path = temp = t.name
    if len(v["players"]) != 2 or v.get("seats") not in (None, 2):
        return None
    players = sorted(v["players"], key=lambda p: p[0])
    records = parse_match((path, 0, {}, seed))[1] if players[0][3] else None
    if temp:
        Path(temp).unlink()
    if records is None:
        return None  # no winner
    records.sort(key=lambda r: r["n"])
    m = {"id": name, "date": v.get("completed_at") or "", "type": v.get("match_type") or "",
         "series": v.get("series"), "won": float(players[0][3] > 0), "names": [str(p[2]) for p in players],
         "bots": [str(p[1] or "name:" + str(p[2])) for p in players], "hands": len(records), "records": records,
         "x": None, "sure": None, "terms": None, "why": None}
    if not records:
        m["why"] = "no hands with both players' cards"
        return m
    rng = np.random.default_rng(seed)
    terms = [ml.hand_terms(r, rng) for r in records]
    x, sure, share = ml.total(records, terms)
    if abs(share - m["won"]) >= DECIDED:
        m["why"] = "the recorded hands do not lead to the result (hands missing, or a crash or forfeit)"
    else:
        m.update(x=x, sure=sure, terms=terms)
    return m


def load(paths, since="", until="9", keep=None, most=None, workers=4):
    """Matches of all paths by date, a later path winning where two hold the same one.

    `keep` filters on the manifest entry before the replay is read; `most` takes that many, evenly spread in time."""
    jobs, temp = {}, []
    for path in map(Path, paths):
        if path.is_file() and ".jsonl" in path.name:
            temp.append(tempfile.TemporaryDirectory())
            unpack(path, temp[-1].name)
            path = Path(temp[-1].name)
        if path.is_file():
            jobs[path.name.split(".")[0]] = (str(path), None)
            continue
        for m, v in json.loads((path / "manifest.json").read_text())["matches"].items():
            when = v.get("completed_at") or ""
            if v.get("seats") == 2 and since <= when < until and (path / f"{m}.json.gz").exists() and (keep is None or keep(v)):
                jobs[m] = (str(path / f"{m}.json.gz"), v)
    ids = sorted(jobs, key=lambda m: ((jobs[m][1] or {}).get("completed_at") or "", m))
    if most and len(ids) > most:
        ids = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, most)]
    todo = [(*jobs[m], int.from_bytes(m.encode()[:6], "big")) for m in ids]
    if len(todo) < 8 or workers < 2:
        got = [_read(j) for j in todo]
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            got = pool.map(_read, todo, chunksize=4)
    for t in temp:
        t.cleanup()
    return sorted((g for g in got if g), key=lambda g: g["date"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("download")
    ap.add_argument("folder")
    args = ap.parse_args()
    print(unpack(args.download, args.folder), "matches in", args.folder)


if __name__ == "__main__":
    main()
