# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fold-out rates of bets into checked pots (flop stabs, delayed c-bets, turn probes).

Population response rates, not causal profit. Our own entry is excluded as the actor.
Usage: python analysis/initiative_spots.py DOWNLOAD [TABLES] [OUT.json]
"""
import json,sys,importlib.util
from pathlib import Path
from collections import defaultdict
spec=importlib.util.spec_from_file_location('history_spots',Path(__file__).with_name('history_spots.py'));spots=importlib.util.module_from_spec(spec);spec.loader.exec_module(spots)
source=Path(sys.argv[1])
limit=int(sys.argv[2]) if len(sys.argv)>2 else 2000
agg=defaultdict(lambda:[0,0,0.]);hands=0
for ti,(header,table) in enumerate(spots.tables(source)):
 if ti>=limit:break
 names={e['entry_id']:e['team_name'] for e in header['entries']}
 for hand in table['hands']:
  hands+=1;before=hand['stacks_before'];n=len(before);stack=before[:];bets=[0]*n;active={i for i,s in enumerate(stack) if s>0};street=0;board=[];shown={};pot=0;pfr=None;flop_bet=False;flop_checked=set();turn_bet=False;pending=[]
  for e in hand['events']:
   kind=e['kind'];seat=e.get('seat');amount=e.get('amount',0)
   if kind=='board':street+=1;board.extend(e['cards']);bets=[0]*n;continue
   if kind=='reveal':shown[seat]=e['cards'][0]
   if kind not in ('ante','blind','check','fold','call','raise'):continue
   for rec in pending:
    if seat in rec[2]:
     rec[2].remove(seat)
     if kind!='fold':rec[3]=False
   if kind=='raise':
    opponents=active-{seat};live={s for s in opponents if stack[s]>0}
    candidate=None
    if street==0:pfr=seat
    elif street==1 and not flop_bet:
     if pfr in flop_checked and seat!=pfr:candidate='flop_stab_after_check'
     flop_bet=True
    elif street==2 and not turn_bet:
     if not flop_bet:candidate='delayed_cbet' if seat==pfr else 'turn_probe' if pfr is not None else 'limped_turn_stab'
     turn_bet=True
    if candidate and len(opponents) in (1,2) and len(live)==len(opponents) and names.get(table['seats'][seat])!='YeziShanYang':
     size=amount/max(1,pot)
     threat=any(shown.get(s,'?')[0] in {c[0] for c in board} for s in opponents)
     key=(candidate,len(opponents),spots.bucket(size,[.4,.6,.8,1.1]),'exposed_pair' if threat else 'no_exposed_pair')
     pending.append([key,seat,set(opponents),True])
    cost=max(0,amount-bets[seat]);stack[seat]-=cost;pot+=cost;bets[seat]=amount
   elif kind in ('ante','blind','call'):
    stack[seat]-=amount;pot+=amount
    if kind!='ante':bets[seat]+=amount
   elif kind=='check' and street==1:flop_checked.add(seat)
   elif kind=='fold':active.discard(seat)
  for key,actor,waiting,folded in pending:
   a=agg[key];a[0]+=1;a[1]+=int(folded and not waiting);a[2]+=(hand['stacks_after'][actor]-before[actor])/max(1,hand['blinds'][1])
 if (ti+1)%250==0:print('tables',ti+1,'hands',hands,flush=True)
rows=[dict(spot=k[0],opponents=k[1],size=k[2],threat=k[3],n=v[0],fold_rate=v[1]/v[0],selected_net_bb=v[2]/v[0]) for k,v in sorted(agg.items()) if v[0]>=50]
out={'source':source.name,'table_limit':limit,'hands':hands,'rows':rows,'caveat':'Observed population responses; selected net bb is confounded by hand selection. Own entry excluded as actor.'}
Path(sys.argv[3] if len(sys.argv)>3 else 'initiative-spots-split.json').write_text(json.dumps(out,indent=2))
for r in rows:
 if r['opponents']==1:print(json.dumps(r),flush=True)
