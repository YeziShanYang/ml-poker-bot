# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Bounded-cost re-jams at full tables, with pessimistic multi-caller value."""
import math
from poker_agent_sdk import Action
import rival_pre as pre
from open_pressure import CALL, equity
from rejam_model import fold_rate


def choose(state,stats,hero,normal):
    # Preserve existing value raises. Add pressure where the donor would flat/fold.
    legal=state.can('raise')
    if legal is None or normal.kind not in ('fold','call') or any(state.config.payouts[3:]):
        return normal
    opponents=[s for s in state.seats if s.seat!=state.seat and s.status in ('active','all_in')]
    if not 3<=len(opponents)<=7 or any(s.status=='all_in' for s in opponents):return normal
    raises=[e for e in state.history if e.kind=='raise']
    if len(raises)!=1 or any(e.kind=='call' for e in state.history):return normal
    opener=next((s for s in opponents if s.seat==raises[0].seat),None)
    if opener is None or opener.bet>.30*(opener.stack+opener.bet):return normal
    bb=max(1,state.blinds.big_blind)
    effective=min(hero.stack+hero.bet,max(s.stack+s.bet for s in opponents))/bb
    if not 15<=effective<=50:return normal
    added=legal.max_amount-hero.bet
    if added!=hero.stack:return normal
    strength=pre.strength3(state.cards)
    _,opener_pfr,_=pre.seat_stats(stats,opener.seat)
    opening_range=max(.025,min(.30,opener_pfr*1.2))
    # Population folds do not justify shoving every holding. Restrict new
    # full-table pressure to hands inside the opener's estimated opening range.
    if strength<1-opening_range:return normal

    size=max(s.seat for s in state.seats)+1
    stacks=[0]*size;paid=[0]*size;bets=[0]*size
    for s in state.seats:stacks[s.seat]=s.stack
    for e in state.history:
        if e.seat is not None and e.kind in ('ante','blind','call','raise'):
            cost=max(0,e.amount-bets[e.seat]) if e.kind=='raise' else e.amount
            paid[e.seat]+=cost
            if e.kind!='ante':bets[e.seat]+=cost
    if sum(paid)!=state.pot:return normal
    initial=[s+p for s,p in zip(stacks,paid)];h=hero.seat;payouts=state.config.payouts
    calls=[];priors=[];costs=[];sticky=False
    for s in opponents:
        vpip,pfr,_=pre.seat_stats(stats,s.seat)
        prior=max(.025,min(.7,pfr*1.2)) if s.seat==opener.seat else 1.
        cost=min(s.stack,max(0,legal.max_amount-s.bet))
        x=(1.,cost/max(1,s.stack),cost/max(1,state.pot+added+cost),
           math.log1p(s.stack/bb)/5,state.players_remaining/8)
        z=sum(a*b for a,b in zip(x,CALL))
        q=1/(1+math.exp(-max(-30,min(30,z))))
        calls.append(max(.01,min(.95,q/prior)));priors.append(prior);costs.append(cost)
        row=stats.get('s',{}).get(str(s.seat),[])
        if len(row)==5 and row[0]>=8 and vpip>.5 and vpip-pfr>.3:sticky=True
    original=math.prod(1-q for q in calls)
    observed=fold_rate(state,effective,opponents,opener.seat)
    # Use the measured re-jam rate for this specific role/stack band. The old
    # generic call model supplies relative caller hazards, not its base rate.
    foldout=min(original,observed) if sticky else observed
    # Scale continuation hazards, preserving who is more likely to call. Unlike
    # just replacing P(all fold), this also tightens the conditional call ranges.
    scale=math.log(foldout)/math.log(original)
    calls=[1-(1-q)**scale for q in calls]
    singles=[foldout*q/(1-q) for q in calls]
    # All branches with >=2 callers receive zero prize equity: a conservative
    # lower bound, with O(seats) branches instead of exponential enumeration.
    if 1-foldout-sum(singles)>.15:return normal
    # Equal opponent stack configurations have identical ICM. This cache exists
    # for this decision only; it carries no hidden state between hands/tables.
    memo={}
    def prize(outcome):
        key=(outcome[h],tuple(sorted(v for i,v in enumerate(outcome) if i!=h)))
        if key not in memo:memo[key]=equity(outcome,h,payouts,initial)
        return memo[key]
    folded=[]
    for s in opponents:
        outcome=stacks[:];outcome[s.seat]+=state.pot
        folded.append(prize(outcome))
    fold_value=max(folded)
    won=stacks[:];won[h]+=state.pot
    jam_value=foldout*prize(won)
    for i,s in enumerate(opponents):
        funded=paid[:];funded[h]+=added;funded[s.seat]+=costs[i]
        remaining=stacks[:];remaining[h]-=added;remaining[s.seat]-=costs[i]
        win=remaining[:];lose=remaining[:];previous=0
        for level in sorted({v for v in funded if v>0}):
            amount=(level-previous)*sum(v>=level for v in funded);previous=level
            hero_eligible=funded[h]>=level;opp_eligible=funded[s.seat]>=level
            if not hero_eligible and not opp_eligible:return normal
            win[h if hero_eligible else s.seat]+=amount
            lose[s.seat if opp_eligible else h]+=amount
        q=pre.eq_vs_top(strength,max(.01,priors[i]*calls[i]))
        jam_value+=singles[i]*(q*prize(win)+(1-q)*prize(lose))
    return Action.raise_to(legal.max_amount) if jam_value>fold_value else normal
