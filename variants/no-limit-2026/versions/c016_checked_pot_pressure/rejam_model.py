# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Stack/position re-jam priors from the round 250d256c spot analysis."""
from poker_agent_sdk import Action
import rival_pre as pre


def fold_rate(state,effective,opponents,opener):
    order,_=pre.orders(state)
    index=order.index(state.seat) if state.seat in order else len(order)
    behind_seats=set(order[index+1:])
    behind=sum(s.seat in behind_seats and s.seat!=opener and s.status=='active' for s in opponents)
    if effective<=15:
        rates=(.725,.63,.55,.47,.47)
        return max(.15,rates[min(behind,4)]-.08*max(0,behind-4))
    if effective<=20:
        rates=(.805,.72,.65)
        return max(.15,rates[min(behind,2)]-.08*max(0,behind-2))
    # Only marginal rates were measured above 20 BB. Apply the observed position
    # penalty conservatively; these deeper position splits are extrapolated.
    return max(.15,(.78 if effective<=30 else .77)-.08*behind)


def cap_deep_jam(state,hero,action):
    legal=state.can('raise')
    if action.kind!='raise' or legal is None or action.amount!=legal.max_amount:return action
    opponents=[s for s in state.seats if s.seat!=state.seat and s.status in ('active','all_in')]
    if not opponents:return action
    bb=max(1,state.blinds.big_blind)
    if min(hero.stack+hero.bet,max(s.stack+s.bet for s in opponents))<=50*bb:return action
    raises=[e for e in state.history if e.kind=='raise']
    target=int(min(50*bb,3*raises[-1].amount if raises else 3.75*bb))
    if target>=legal.min_amount:return Action.raise_to(target)
    return Action.call() if state.can('call') else pre.passive(state)
