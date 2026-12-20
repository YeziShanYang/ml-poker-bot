# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Joint card/runout and response sampling with explicit side-pot chip values."""
import itertools
import json
import math
import random
import time
from pathlib import Path
import eval7
from strategy_core import DECK,CARDS,board_info,features,probabilities
MODEL=json.loads(Path(__file__).with_name('response_model.json').read_text())['weights']
_rng=random.Random(88126)
ORDERS=tuple(tuple(_rng.sample(DECK,len(DECK))) for _ in range(128))
UNIFORMS=tuple(tuple(_rng.random() for _ in range(8)) for _ in range(128))
del _rng
INDEX={c:i for i,c in enumerate(DECK)}

def _history(state,opponents):
    paid={s.seat:0 for s in state.seats};bets=dict(paid);contexts={};pot=0;board=[]
    active={s.seat for s in state.seats if s.status!='busted'};by_id={s.seat:s for s in state.seats};last_raiser=None
    for e in state.history:
        k,s=e.kind,e.seat
        if k=='board':board.extend(e.cards);bets=dict.fromkeys(bets,0);last_raiser=None;continue
        if s is None:continue
        if k=='fold':active.discard(s)
        if k in ('ante','blind','call','raise','check'):
            cost=max(0,e.amount-bets[s]) if k=='raise' else e.amount
            if len(board)>=3 and k in ('check','call','raise') and s in by_id:
                call=max(bets.values())-bets[s];stack=by_id[s].stack+cost
                label=2 if k=='raise' else 1
                aggressor=by_id.get(last_raiser)
                threat=aggressor.shown_cards[0] if call>0 and aggressor is not None and aggressor.shown_cards else None
                history=contexts.setdefault(s,[])
                history.append((board_info(tuple(board)),stack,pot,call,len(active),label,call>0,stack>call or label==2,threat,paid[s]))
                if len(history)>3:history.pop(0)
            paid[s]+=cost;pot+=cost
            if k!='ante':bets[s]+=cost
            if k=='raise':last_raiser=s
    # Reconcile an uncalled refund, when present in the authoritative pot.
    excess=sum(paid.values())-state.pot
    if excess>0:
        order=sorted(paid,key=paid.get,reverse=True)
        if len(order)>1:
            cut=min(excess,max(0,paid[order[0]]-paid[order[1]]));paid[order[0]]-=cut
    for seat,history in contexts.items():
        corrected=[]
        for info,old_stack,pot,call,players,label,fold,raise_,threat,prior_paid in history:
            stack=by_id[seat].stack+paid[seat]-prior_paid
            corrected.append((info,stack,pot,call,players,label,fold,stack>call or label==2,threat))
        contexts[seat]=corrected
    return paid,contexts

def _net(state,hero,opponents,paid,ranks,callers,added,costs):
    if not callers:return float(state.pot)
    final=paid.copy();final[hero.seat]+=added
    for i in callers:final[opponents[i].seat]+=costs[i]
    cap=final[hero.seat];levels=sorted({min(v,cap) for v in final.values() if v>0})
    result=0.;previous=0
    for level in levels:
        amount=(level-previous)*sum(v>=level for v in final.values());previous=level
        if amount<=0:continue
        best=ranks[0];ties=1
        for i in callers:
            if final[opponents[i].seat]<level:continue
            rank=ranks[i+1]
            if rank>best:best=rank;ties=1
            elif rank==best:ties+=1
        if ranks[0]==best:result+=amount/ties
    return result-added

def choose(state,hero,opponents,risk,fractions=(.5,1.),allow_jam=True):
    if not 3<=len(state.board)<=5 or not opponents or any(len(s.shown_cards)!=1 for s in opponents):return None
    started=time.perf_counter();n=len(opponents);legal_raise=state.can('raise');call=min(state.to_call,hero.stack)
    check=bool(state.can('check'));can_call=bool(state.can('call'))
    # Each plan is a total street bet. Fold/check/call plus two value/pressure sizes.
    plans=[]
    if check:plans.append(('check',hero.bet))
    elif can_call:plans.append(('call',hero.bet+call))
    if legal_raise:
        for fraction in fractions:
            target=hero.bet+call+int(fraction*(state.pot+call))
            if target>=legal_raise.min_amount:plans.append(('raise',min(legal_raise.max_amount,target)))
        if allow_jam and hero.stack<=3*(state.pot+call):plans.append(('raise',legal_raise.max_amount))
    plans=list(dict.fromkeys(plans))
    if not plans:return None
    paid,contexts=_history(state,opponents)
    dead=set(state.cards+state.board+tuple(state.variant.get('discarded',())))
    for s in state.seats:dead.update(s.shown_cards)
    seed=17
    for c in sorted(dead):seed=(seed*131+INDEX[c]+1)&0xffffffff
    current=board_info(tuple(state.board));future=5-len(state.board)
    total=[0.]*len(plans);second=[0.]*len(plans);weight_sum=weight_square=0.;samples=0
    count=max(8,48//(n+1))
    for sample in range(count):
        order=ORDERS[(seed+sample*37)&127]
        available=[c for c in order if c not in dead]
        hidden=available[:n];runout=tuple(available[n:n+future]);board=tuple(state.board)+runout
        ranks=[eval7.evaluate(tuple(CARDS[c] for c in tuple(state.cards)+board))]
        weight=1.;base_features=[]
        for i,s in enumerate(opponents):
            exposed=s.shown_cards[0];ranks.append(eval7.evaluate(tuple(CARDS[c] for c in (exposed,hidden[i])+board)))
            for context in contexts.get(s.seat,()):
                info,stack,pot,price,players,label,fold,raise_,threat=context
                x=features(hidden[i],exposed,info,stack,pot,price,players,threat)
                weight*=max(1e-6,probabilities(x,MODEL,fold,raise_)[label])
            threat=hero.shown_cards[0] if hero.shown_cards else None
            base_features.append(features(hidden[i],exposed,current,s.stack,state.pot,0,n+1,threat))
        if weight<=0:continue
        for pi,(kind,target) in enumerate(plans):
            added=target-hero.bet;costs=[];responses=[]
            for i,s in enumerate(opponents):
                price=min(max(0,target-s.bet),s.stack);costs.append(price)
                if s.status=='all_in' or price==0:responses.append((0.,1.,0.));continue
                x=list(base_features[i]);pot=state.pot+added
                x[6]=price/max(1,s.stack);x[7]=price/max(1,pot+price);x[8]=math.log1p(s.stack/max(1,pot))/4
                fold,cont,raise_=probabilities(x,MODEL,True,s.stack>price and hero.stack>added)
                if hero.stack==added:cont+=raise_;raise_=0.
                responses.append((fold,cont,raise_))
            # A re-raise is costed as abandoning this plan; future good decisions
            # can improve on it. All-in plans have no further hero decision.
            no_raise=math.prod(f+c for f,c,r in responses)
            value=-(1-no_raise)*added
            if n<=2:
                for subset in range(1<<n):
                    probability=1.;callers=[]
                    for i,(f,c,r) in enumerate(responses):
                        if subset&(1<<i):probability*=c;callers.append(i)
                        else:probability*=f
                    if probability:value+=probability*_net(state,hero,opponents,paid,ranks,callers,added,costs)
            elif no_raise>0:
                uniforms=UNIFORMS[(seed+sample*19)&127]
                callers=[i for i,(f,c,r) in enumerate(responses) if uniforms[i]<c/max(1e-12,f+c)]
                value+=no_raise*_net(state,hero,opponents,paid,ranks,callers,added,costs)
            value-=risk*added
            total[pi]+=weight*value;second[pi]+=weight*value*value
        weight_sum+=weight;weight_square+=weight*weight;samples+=1
        # Leave room for SDK memory transfer and the surrounding decision logic.
        if samples>=4 and time.perf_counter()-started>.00035:break
    if not weight_sum:return None
    baseline=0. if not check else -float('inf');best=None;best_value=baseline
    for i,plan in enumerate(plans):
        value=total[i]/weight_sum
        if value>best_value:
            best_value=value;best=plan
    return best
