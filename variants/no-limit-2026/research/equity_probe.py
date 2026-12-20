# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Offline Bay Area equity probes; selections use flop information only."""
import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for package in ('eval7','pyparsing'):
spec=importlib.util.spec_from_file_location('bot',ROOT/'versions/c003_revealed_river/agent.py')
bot=importlib.util.module_from_spec(spec);spec.loader.exec_module(bot)
import eval7
assert bot.eval7

scores=sorted(bot._preflop(cards) for cards in itertools.combinations(bot.DECK,3))
cutoffs={str(frac):scores[int(len(scores)*(1-frac))] for frac in (1.0,.5,.25)}
print(json.dumps({'range_cutoffs':cutoffs}),flush=True)
rng=random.Random(2606)
hands=[('As','Kd','4h'),('As','Jd','4h'),('As','Js','4h'),('Ac','Qd','Jh'),('6s','6d','2c'),('9s','9d','2c'),('Ts','Td','2c'),('Qs','Qd','2c'),('As','Ah','2c'),('7s','8s','9h')]
class Selection:
    pass
def keep(cards,flop):
    state=Selection();state.cards=cards;state.board=flop
    discard=bot._select(state).cards[0]
    return tuple(c for i,c in enumerate(cards) if i!=discard)
if __name__ == '__main__':
    rows=[]
    samples=int(sys.argv[1]) if len(sys.argv)>1 else 3000
    for hero in hands:
        deck=[c for c in bot.DECK if c not in hero]
        for freq,cutoff in cutoffs.items():
            wins=ties=0
            for _ in range(samples):
                while True:
                    deal=rng.sample(deck,8)
                    opp=tuple(deal[:3])
                    if bot._preflop(opp)>=cutoff:
                        break
                board=tuple(deal[3:]);flop=board[:3]
                h=bot._rank(keep(hero,flop)+board)
                v=bot._rank(keep(opp,flop)+board)
                wins+=h>v;ties+=h==v
            p=(wins+.5*ties)/samples
            row={'hero':hero,'shove_range_fraction':float(freq),'samples':samples,'equity':round(p,4),'approx_se':round((p*(1-p)/samples)**.5,4),'heuristic':round(bot._preflop(hero),4)}
            rows.append(row);print(json.dumps(row),flush=True)
    (ROOT/'research/results/equity-probes.json').write_text(json.dumps({'cutoffs':cutoffs,'rows':rows,'opponent_selection':'c003 flop-only selection','caveat':'Sampling uncertainty and model mismatch; not opponent ground truth.'},indent=2))
