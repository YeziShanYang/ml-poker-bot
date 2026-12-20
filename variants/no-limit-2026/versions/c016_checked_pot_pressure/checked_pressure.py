# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Take initiative after checks; scoped to measured heads-up raised-pot spots."""
from poker_agent_sdk import Action


def choose(state,hero,opponent,info,exposed_better):
    if state.to_call or len(state.board) not in (3,4) or opponent.status!='active':return None
    # Preserve normal value sizing; new pressure fills weak-hand check paths.
    if info['tier']>=3 or exposed_better:return None
    if not opponent.shown_cards:return None
    if opponent.shown_cards[0][0] in {c[0] for c in state.board}:return None
    legal=state.can('raise')
    if legal is None:return None
    target=int(.75*state.pot)
    # Keep the sampled bet size in its measured band and avoid an accidental jam
    # or a shallow caller for whom the population fold rate is inapplicable.
    if not legal.min_amount<=target<=legal.max_amount:return None
    if target>.5*min(hero.stack,opponent.stack):return None
    street=0;pfr=None;flop_checks=set();flop_bet=False;current_bet=False
    for event in state.history:
        if event.kind=='board':street+=1;current_bet=False
        elif event.kind=='raise':
            current_bet=True
            if street==0:pfr=event.seat
            elif street==1:flop_bet=True
        elif street==1 and event.kind=='check':flop_checks.add(event.seat)
    if pfr is None or current_bet:return None
    if len(state.board)==3:
        if pfr!=opponent.seat or opponent.seat not in flop_checks or flop_bet:return None
    elif flop_bet or not {hero.seat,opponent.seat}<=flop_checks:
        return None
    return Action.raise_to(target)
