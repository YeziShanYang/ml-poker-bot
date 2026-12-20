# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Generate import-time lookup data offline; never simulate inside the bot."""
import itertools
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import equity_probe as probe

bot=probe.bot
R=bot.RANKS
def key(cards):
    ranks=''.join(sorted((c[0] for c in cards),key=R.index,reverse=True))
    suited=[''.join(sorted((c[0] for c in cards if c[1]==s),key=R.index,reverse=True)) for s in 'cdhs']
    return ranks+':'+''.join(g for g in suited if len(g)>1)

reps={key(c):c for c in itertools.combinations(bot.DECK,3) if bot._preflop(c)>=.58}
if len(sys.argv)>2 and sys.argv[2]=='premium':
    def useful(cards):
        values=[bot.VALUES[c] for c in cards]
        pair=max((v for v in values if values.count(v)>1),default=0)
        return pair>=9 or (not pair and max(values)>=13 and sum(v>=10 for v in values)>=2)
    reps={k:v for k,v in reps.items() if useful(v)}
if len(sys.argv)>2 and sys.argv[2]=='missing':
    existing=json.loads((probe.ROOT/'versions/c005_continued_shoves/equity.json').read_text())
    reps={k:v for k,v in reps.items() if k not in existing}
rng=random.Random(7004)
samples=int(sys.argv[1]) if len(sys.argv)>1 else 1000
rows={};started=time.monotonic()
print('classes',len(reps),flush=True)
for index,(name,hero) in enumerate(sorted(reps.items())):
    deck=[c for c in bot.DECK if c not in hero]
    result=[]
    for cutoff in (probe.cutoffs['0.25'],probe.cutoffs['0.5'],probe.cutoffs['1.0']):
        wins=0.
        for _ in range(samples):
            while True:
                deal=rng.sample(deck,8);opp=tuple(deal[:3])
                if bot._preflop(opp)>=cutoff:break
            board=tuple(deal[3:]);flop=board[:3]
            h=bot._rank(probe.keep(hero,flop)+board)
            v=bot._rank(probe.keep(opp,flop)+board)
            wins+=(h>v)+.5*(h==v)
        result.append(round(wins/samples,4))
    rows[name]=result
    if index%50==0:print(index,round(time.monotonic()-started,1),flush=True)
    if index%100==0:
        (probe.ROOT/'research/results/equity-table-progress.json').write_text(json.dumps(rows))
out=probe.ROOT/(sys.argv[3] if len(sys.argv)>3 else 'research/results/equity.json')
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(rows,separators=(',',':')))
(probe.ROOT/'research/results/equity-table-metadata.json').write_text(json.dumps({'samples_per_class_per_range':samples,'classes':len(rows),'cutoffs':probe.cutoffs,'elapsed_seconds':time.monotonic()-started,'selection':'c003 flop-only selection for both players','ranges':'top 25%, top 50%, all hands under existing preflop heuristic','seed':7004},indent=2))
print('done',len(rows),flush=True)
