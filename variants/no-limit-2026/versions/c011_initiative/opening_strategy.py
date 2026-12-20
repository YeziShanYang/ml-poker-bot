# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Position-first raise/fold and deeper open-jam strategy from the real-field analysis."""
from poker_agent_sdk import Action
import rival_pre as pre

def opening(state,hero):
    if any(e.kind in ('call','raise') for e in state.history):return None
    opponents=[s for s in state.seats if s.seat!=state.seat and s.status in ('active','all_in')]
    if not opponents:return None
    bb=max(1,state.blinds.big_blind)
    effective=min(hero.stack+hero.bet,max(s.stack+s.bet for s in opponents))/bb
    if effective<=13:return None
    _,order=pre.orders(state);n=len(order)
    if n==2:fraction=.60 if state.seat==state.button else .25
    elif n==3:fraction=.45 if state.seat==order[-1] else .30
    elif state.seat==order[-1]:fraction=.40
    elif state.seat==order[0]:fraction=.25
    elif state.seat==order[-2]:fraction=.30
    else:fraction=.18
    top=1-pre.strength3(state.cards)
    if top>fraction:return pre.passive(state)
    # Good late-position holdings can apply full pressure before becoming desperate.
    jam_range=fraction*max(.20,(30-effective)/30)
    if effective<=30 and top<=jam_range:return pre.jam(state)
    size=(2.2 if effective<=25 else 2.5)*bb
    return pre.do_raise(state,max(size,hero.bet+state.to_call+bb))
