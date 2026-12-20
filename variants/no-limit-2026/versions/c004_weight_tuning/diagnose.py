# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Small offline sensitivity diagnostic; no tournament simulation or harness imports."""
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace
from poker_agent_protocol.game import GameState, Seat, TableConfig, BlindLevel, LegalAction, is_legal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

def load(path, name):
    spec=importlib.util.spec_from_file_location(name, path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base=load(ROOT/'candidates/c002_final_baseline/agent.py','c002')
variants={name:load(HERE/name/'agent.py','c004_'+name) for name in ('half','control','double')}
rng=random.Random(4004)
blind=BlindLevel(10,20)

def state(hole, board, reveals, discard, call, raising=False):
    n=len(reveals)
    seats=(Seat(0,2000,0,'active'),)+tuple(Seat(i+1,2000,call,'active',(r,)) for i,r in enumerate(reveals))
    config=TableConfig('diagnostic',0,n+1,'bay_area',2000,(blind,),20,250,(50,30,20),1,65536,100)
    legal=(LegalAction('fold'),LegalAction('call')) if call else (LegalAction('check'),)
    if raising and call < 1000: legal += (LegalAction('raise',max(20,2*call),2000),)
    return GameState(events=(),hand_number=1,seat=0,cards=tuple(hole),board=tuple(board),pot=max(200,n*call),to_call=call,legal_actions=legal,history=(),seats=seats,button=n,blind_level=0,blinds=blind,hands_until_next_level=20,players_remaining=n+1,bust_order=(),config=config,variant={'discarded':[discard]},phase='betting',time_bank_ms=100)

# Differential checks exercise direct _decide too, so act's fallback cannot hide errors.
parity=0
changed={name:0 for name in variants}
for i in range(1024):
    n=1+i%3
    deal=rng.sample(base.DECK,3+5+n)
    original=tuple(deal[:3]); flop=tuple(deal[3:6])
    selection=base._select(SimpleNamespace(cards=original,board=flop))
    kept=tuple(c for j,c in enumerate(original) if j!=selection.cards[0])
    discard=original[selection.cards[0]]
    phase=i%5
    board=() if phase==0 else tuple(deal[3:3+min(5,phase+1)])
    hole=original if not board else kept
    call=(0,20,50,100,200,1500)[i%6]
    s=state(hole,board,deal[8:8+n],discard,call,raising=bool(i%2))
    if phase==1:
        s=SimpleNamespace(**{field:getattr(s,field) for field in GameState.__dataclass_fields__})
        s.phase='select'; s.cards=original; s.board=flop; s.legal_actions=(LegalAction('select'),)
        s.can=lambda kind: next((a for a in s.legal_actions if a.kind==kind),None)
    assert s.phase in ('betting','select') and s.blinds.big_blind==20
    reference=base._decide(s)
    assert variants['control']._decide(s)==reference
    parity+=1
    for name,module in variants.items():
        action=module._decide(s)
        assert is_legal(action,s.legal_actions)
        assert module.Agent().act(s,b'bad memory')[0]==action
        if action!=reference:
            assert s.phase=='betting' and n==1 and len(s.board) in (3,4) and call<1400
            assert {reference.kind,action.kind}<={'call','fold'}
            changed[name]+=1

# Public-state labels integrate over unknown hidden cards AND latent discards.
# The selection prior conditions on revealed card using c002's actual selector.
# Neither prior is conditioned on an opponent betting/calling range.
rows=[]
for i in range(128):
    deal=rng.sample(base.DECK,9)
    original=tuple(deal[:3]); flop=tuple(deal[3:6]); opp_original=list(deal[6:9])
    own_choice=base._select(SimpleNamespace(cards=original,board=flop))
    hero=tuple(c for j,c in enumerate(original) if j!=own_choice.cards[0])
    discard=original[own_choice.cards[0]]
    opp_choice=base._select(SimpleNamespace(cards=opp_original,board=flop))
    reveal=opp_original[opp_choice.cards[1]]
    board=flop if i%2==0 else flop+(rng.choice([c for c in base.DECK if c not in deal]),)
    odds_target=(0.1,0.2,0.25,1/3,0.4)[i%5]
    call=round(200*odds_target/(1-odds_target))
    s=state(hero,board,(reveal,),discard,call)
    odds=call/(s.pot+call)
    public_known=set(original+board+(reveal,))
    available=[c for c in base.DECK if c not in public_known]
    actions={name:module._decide(s).kind for name,module in variants.items()}
    hero_cards=[base.EVAL_CARDS[c] for c in hero]
    for prior in ('uniform','c002_select'):
        equity=0.0; accepted=0; attempts=0
        while accepted<128 and attempts<4096:
            attempts+=1
            hidden,latent_discard=rng.sample(available,2)
            if prior=='c002_select':
                triple=[reveal,hidden,latent_discard]
                rng.shuffle(triple)
                choice=base._select(SimpleNamespace(cards=triple,board=flop))
                if triple[choice.cards[1]]!=reveal:
                    continue
                retained=[c for j,c in enumerate(triple) if j!=choice.cards[0]]
                hidden=next(c for c in retained if c!=reveal)
                latent_discard=triple[choice.cards[0]]
            remaining=[c for c in available if c not in (hidden,latent_discard)]
            runout=rng.sample(remaining,5-len(board))
            final=[base.EVAL_CARDS[c] for c in board+tuple(runout)]
            ours=base.eval7.evaluate(hero_cards+final)
            theirs=base.eval7.evaluate([base.EVAL_CARDS[reveal],base.EVAL_CARDS[hidden]]+final)
            equity += 1.0 if ours>theirs else 0.5 if ours==theirs else 0.0
            accepted+=1
        assert accepted>0
        equity/=accepted
        rows.append(dict(index=i,split='train' if i<64 else 'holdout',street=len(board),prior=prior,samples=accepted,attempts=attempts,equity=equity,odds=odds,actions=actions,position='not modeled in diagnostic'))
summary={'seed':4004,'parity_states':parity,'differing_actions':changed,'rows':len(rows),'metrics':[]}
for split in ('train','holdout'):
    for prior in ('uniform','c002_select'):
        subset=[r for r in rows if r['split']==split and r['prior']==prior]
        for name in variants:
            regret=[]; edges=[]
            for row in subset:
                edge=row['equity']-row['odds']
                realized=edge if row['actions'][name]=='call' else 0.0
                regret.append(max(0.0,edge)-realized)
                edges.append(realized)
            summary['metrics'].append(dict(split=split,prior=prior,profile=name,states=len(subset),calls=sum(r['actions'][name]=='call' for r in subset),mean_regret_final_pot=sum(regret)/len(regret),mean_call_edge_final_pot=sum(edges)/len(edges),min_samples=min(r['samples'] for r in subset)))
(HERE/'diagnostic_states.json').write_text(json.dumps(rows,indent=2)+'\n')
(HERE/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
