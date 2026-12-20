# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Aggregate owner-only decision diagnostics; no hidden opponent cards are inferred."""
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('baseline', ROOT / 'versions/c002_final_baseline/agent.py')
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)

def analyze(path):
    groups = defaultdict(lambda: defaultdict(float))
    with open(path) as source:
        header = json.loads(next(source))
        for line in source:
            table = json.loads(line)
            own = json.loads(next(source))['you']
            seat = own['seat']
            kept = {(e['hand']): tuple(e['cards']) for e in own.get('private_events', []) if e['kind'] == 'kept'}
            for hand, deal in zip(table['hands'], own['cards']):
                if not deal:
                    continue
                board, shown, folded = [], {}, set()
                first = True
                forced = 0
                bets = [0] * len(hand['stacks_before'])
                for event in hand['events']:
                    kind, who = event['kind'], event.get('seat')
                    if first and who == seat and kind in ('blind', 'ante'):
                        forced += event.get('amount', 0)
                    facing_raise = max(bets) > hand['blinds'][1]
                    if kind == 'board':
                        board.extend(event['cards'])
                        bets = [0] * len(bets)
                    elif kind in ('reveal', 'show'):
                        shown[who] = tuple(event['cards'])
                    elif kind == 'fold':
                        folded.add(who)
                    if who is not None and kind in ('blind', 'call', 'raise'):
                        bets[who] = event.get('amount', 0) if kind == 'raise' else bets[who] + event.get('amount', 0)
                    if who != seat or kind not in ('fold', 'check', 'call', 'raise'):
                        continue
                    if not board and first:
                        first = False
                        strength = bot._preflop(deal)
                        bucket = 'weak' if strength < .62 else 'medium' if strength < .78 else 'premium'
                        key = 'preflop_first_' + kind + '_' + bucket
                        groups[key]['hands'] += 1
                        groups[key]['net_bb'] += (hand['stacks_after'][seat] - hand['stacks_before'][seat]) / hand['blinds'][1]
                        groups[key]['net_vs_immediate_fold_bb'] += (hand['stacks_after'][seat] - hand['stacks_before'][seat] + forced) / hand['blinds'][1]
                        groups[key]['initial_cost_bb'] += event.get('amount', 0) / hand['blinds'][1]
                        if kind == 'call':
                            detail = key + ('_facing_raise' if facing_raise else '_unraised')
                            groups[detail]['hands'] += 1
                            groups[detail]['net_vs_immediate_fold_bb'] += (hand['stacks_after'][seat] - hand['stacks_before'][seat] + forced) / hand['blinds'][1]
                    if len(board) == 5 and hand['hand'] in kept:
                        rank = bot._rank(tuple(board) + kept[hand['hand']])
                        beaten = any(bot._rank(tuple(board) + cards) > rank for s, cards in shown.items() if s != seat and s not in folded)
                        if beaten:
                            groups['river_publicly_beaten_' + kind]['decisions'] += 1
                            groups['river_publicly_beaten_' + kind]['amount'] += event.get('amount', 0)
    return {k: dict(v) for k, v in sorted(groups.items())}

if __name__ == '__main__':
    print(json.dumps(analyze(sys.argv[1]), indent=2))
