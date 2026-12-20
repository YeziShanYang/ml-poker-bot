# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Compare calls, raises and isolation jams using current-hand conditional ranges."""
import itertools,json,math
from pathlib import Path
import rival_pre as pre
import base_select as base
from poker_agent_sdk import Action
from rejam_model import fold_rate
CALL=json.loads(Path(__file__).with_name('call_model.json').read_text())['weights']
OPEN=json.loads(Path(__file__).with_name('open_model.json').read_text())

def equity(stacks,h,payouts,initial):
    if stacks[h]<=0:
        survivors=sum(s>0 for s in stacks)
        above=sum(i!=h and initial[i]>=initial[h] and stacks[i]<=0 and initial[i]>0 for i in range(len(stacks)))
        place=survivors+above
        return payouts[place] if place<len(payouts) else 0.
    total=sum(stacks);hero=stacks[h];paid=tuple(payouts)+(0,0,0);first=hero/total
    others=[s for i,s in enumerate(stacks) if i!=h and s>0]
    weights=[a/(total-a) for a in others]
    third=0.
    if paid[2]:
        for i,a in enumerate(others):
            for j in range(i):
                b=others[j]
                third+=(weights[i]*b+weights[j]*a)/(total-a-b)
    return first*(paid[0]+paid[1]*sum(weights)+paid[2]*third)

def choose(state,stats,hero,seats,normal):
    legal=state.can('raise')
    if legal is None or any(state.config.payouts[3:]):return normal
    opponents=[s for s in state.seats if s.seat!=state.seat and s.status in ('active','all_in')]
    if not 1<=len(opponents)<=2:return normal
    bb=max(1,state.blinds.big_blind);effective=min(hero.stack+hero.bet,max(s.stack+s.bet for s in opponents))/bb
    facing_raise=any(e.kind=='raise' for e in state.history)
    if not 13<effective<=(50 if facing_raise else 30):return normal
    h=state.seat;size=max(s.seat for s in state.seats)+1;stack=[0]*size;paid=[0]*size
    for s in state.seats:stack[s.seat]=s.stack
    street_bets=[0]*size;raise_levels={};callers_seen=set();raise_count=0
    for e in state.history:
        if e.seat is None:continue
        if e.kind in ('ante','blind','call','raise'):
            cost=max(0,e.amount-street_bets[e.seat]) if e.kind=='raise' else e.amount
            paid[e.seat]+=cost
            if e.kind!='ante':street_bets[e.seat]+=cost
        if e.kind=='raise':raise_count+=1;raise_levels[e.seat]=raise_count
        elif e.kind=='call':callers_seen.add(e.seat)
    priors=[]
    for s in opponents:
        vpip,pfr,_=pre.seat_stats(stats,s.seat)
        if s.seat in raise_levels:
            level=raise_levels[s.seat];r=pfr*(1.2 if level==1 else .35 if level==2 else .2)
            if s.status=='all_in':r=max(r,min(.5,.12+1.6/max(1.,(s.stack+s.bet)/bb)))
            r=max(.025,min(.7,r))
        elif s.seat in callers_seen:r=max(.025,min(1.,vpip-pfr))
        else:r=1.
        priors.append(r)
    initial=[a+b for a,b in zip(stack,paid)];payouts=state.config.payouts
    fold_values=[]
    for s in opponents:
        settled=stack[:];settled[s.seat]+=state.pot;fold_values.append(equity(settled,h,payouts,initial))
    folded=max(fold_values);p=pre.strength3(state.cards)
    if normal.kind=='raise':ordinary=normal.amount
    elif raise_count:ordinary=max(legal.min_amount,3*max(street_bets))
    else:ordinary=int(max(3.75*bb,hero.bet+state.to_call+bb))
    ordinary=max(legal.min_amount,min(legal.max_amount,ordinary))
    plans=[('raise',ordinary),('raise',legal.max_amount)]
    if normal.kind=='call' and state.can('call'):
        plans.insert(0,('call',hero.bet+min(state.to_call,hero.stack)))
    plans=list(dict.fromkeys(plans))
    best=normal;best_value=folded
    for kind,target in plans:
        added=target-hero.bet;costs=[];calls=[];eqs=[]
        for i,s in enumerate(opponents):
            cost=min(max(0,target-s.bet),s.stack);costs.append(cost)
            if s.status=='all_in' or cost==0:
                calls.append(1.);eqs.append(pre.eq_vs_top(p,priors[i]));continue
            x=(1.,cost/max(1,s.stack),cost/max(1,state.pot+added+cost),math.log1p(s.stack/bb)/5,state.players_remaining/8)
            z=sum(a*b for a,b in zip(x,CALL));q=1/(1+math.exp(-max(-30,min(30,z))))
            # Bayes on nested percentile ranges: a previous raiser/caller starts
            # from a narrower range, so its conditional continuation rate rises.
            calls.append(min(1.,q/priors[i]));eqs.append(pre.eq_vs_top(p,min(q,priors[i])))
        if (kind=='raise' and target==legal.max_amount and raise_count==1
                and not callers_seen and all(s.status=='active' for s in opponents)):
            opener=next((s for s in opponents if s.seat in raise_levels),None)
            if opener is not None and opener.bet<=.30*(opener.stack+opener.bet):
                old_calls=[max(.01,min(.95,q)) for q in calls]
                old_fold=math.prod(1-q for q in old_calls)
                pf=fold_rate(state,effective,opponents,opener.seat)
                scale=math.log(pf)/math.log(old_fold)
                calls=[1-(1-q)**scale for q in old_calls]
                eqs=[pre.eq_vs_top(p,max(.01,r*q)) for r,q in zip(priors,calls)]
        probabilities=[]
        for subset in range(1<<len(opponents)):
            probability=1.
            for i,q in enumerate(calls):probability*=q if subset&(1<<i) else 1-q
            probabilities.append(probability)
        if kind=='raise' and target!=legal.max_amount and not raise_count and not callers_seen:
            values=[base.VALUES[c] for c in state.cards]
            x=(1.,base._preflop(state.cards),values.count(14)/3,values.count(13)/3,len(opponents)/7,
               math.log1p(added/bb)/3,math.log1p(state.pot/bb)/3,math.log1p(hero.stack/bb)/5,hero.bet/bb,0.,
               sum(s.stack<8*bb for s in opponents)/len(opponents))
            z=sum(a*b for a,b in zip(x,OPEN['weights']));pf=1/(1+math.exp(-max(-30,min(30,z))))
            pf=min(pf,OPEN['bins'][min(9,int(pf*10))]['lower'])
            old=probabilities[0];probabilities=[pf]+[q*(1-pf)/max(1e-12,1-old) for q in probabilities[1:]]
        value=0.
        for subset,probability in enumerate(probabilities):
            if not probability:continue
            callers=[i for i in range(len(opponents)) if subset&(1<<i)]
            if not callers:
                won=stack[:];won[h]+=state.pot;value+=probability*equity(won,h,payouts,initial);continue
            funded=paid[:];funded[h]+=added;remaining=stack[:];remaining[h]-=added
            for i in callers:
                s=opponents[i].seat;funded[s]+=costs[i];remaining[s]-=costs[i]
            levels=sorted({v for v in funded if v>0})
            def settlement(priority):
                final=remaining[:];previous=0
                for level in levels:
                    amount=(level-previous)*sum(v>=level for v in funded);previous=level
                    winner=next((s for s in priority if funded[s]>=level),None)
                    if winner is not None:final[winner]+=amount
                return equity(final,h,payouts,initial)
            ids=[opponents[i].seat for i in callers]
            ew=settlement([h]+ids);el=min(settlement(list(order)+[h]) for order in itertools.permutations(ids))
            # A conservative joint-win bound avoids multiplying heads-up equities.
            q=max(0.,sum(eqs[i] for i in callers)-len(callers)+1)
            value+=probability*(q*ew+(1-q)*el)
        if value>best_value:
            best_value=value;best=Action.call() if kind=='call' else Action.raise_to(target)
    return best
