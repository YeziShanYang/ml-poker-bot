# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Real-field pressure and defense, bounded by the exposed current cards."""
from poker_agent_sdk import Action
import tag_post as post
import base_select as base
import strategy_core as core
import value_engine


def live_outs(state, info):
    if not (info['fd'] or info['oesd'] or info['gut']):return 0,False
    cards=tuple(state.cards)+tuple(state.board)
    dead=set(cards)|set(state.variant.get('discarded',()))
    for seat in state.seats:dead.update(seat.shown_cards)
    mask=0
    for c in cards:mask|=core.BIT[c]
    straight=core.OUTS[mask] if info['oesd'] or info['gut'] else 0
    suits={s for s in 'cdhs' if sum(c[1]==s for c in cards)==4
           and any(c[1]==s for c in state.cards)}
    outs={c for c in core.DECK if c not in dead
          and (c[1] in suits or core.BIT[c]&straight)}
    nut_flush=any('A'+s in state.cards for s in suits)
    return len(outs),nut_flush


def called_flop(state, opponent):
    street=0;bet=False
    for e in state.history:
        if e.kind=='board':
            street+=1
        elif street==1 and e.kind=='raise':
            bet=e.seat==state.seat
        elif street==1 and e.kind=='call' and e.seat==opponent and bet:
            return True
    return False


def decide(state, default=None):
    info=None
    def fallback():
        return default if default is not None else post.postflop(state,info)
    if len(state.board) not in (3,4):return fallback()
    opponents=[s for s in state.seats if s.seat!=state.seat and s.status in ('active','all_in')]
    if len(opponents)!=1 or opponents[0].status!='active':return fallback()
    opp=opponents[0];hero=post.me(state)
    info=post.analyze(state.cards,state.board)
    floor=base._rank(tuple(state.board)+tuple(opp.shown_cards)) if opp.shown_cards else 0
    exposed_better=(floor>>24)>=1 and floor>info['value']
    outs,nut_flush=live_outs(state,info)
    strong_draw=outs>=6
    aggressor=post.preflop_aggressor(state)
    if state.to_call<=0:
        if len(state.board)==3 and aggressor==state.seat:
            if exposed_better and not strong_draw:return post.check_or_fold(state)
            return post.bet_pot_frac(state,.85)
        if len(state.board)==4 and aggressor==state.seat:
            if exposed_better and not strong_draw:return post.check_or_fold(state)
            if info['tier']>=5:return post.bet_pot_frac(state,1.25)
            if info['tier']>=3 or strong_draw:return post.bet_pot_frac(state,.8)
            # Air only gets a polar overbet after a called flop c-bet. Current
            # hidden-card ranges, dead cards and payout risk must support it.
            target=int(1.25*state.pot)
            if (called_flop(state,opp.seat) and min(hero.stack,opp.stack)>=target
                    and state.can('raise') and target>=state.can('raise').min_amount):
                plan=value_engine.choose(state,hero,opponents,base._risk(state,hero),
                                         fractions=(1.25,),allow_jam=False)
                if plan is not None and plan[0]=='raise':return Action.raise_to(plan[1])
            return post.check_or_fold(state)
        return fallback()
    if (len(state.board)==3 and aggressor==opp.seat and hero.bet==0
            and post.street_raises(state)==1
            and opp.bet/max(1,state.pot-opp.bet)<=.55):
        ranks=[core.VALUE[c] for c in state.board]
        dry=(len(set(ranks))==3 and max(ranks)-min(ranks)>4
             and max(sum(c[1]==s for c in state.board) for s in 'cdhs')<3)
        overcards=dry and all(core.VALUE[c]>max(ranks) for c in state.cards)
        defend=info['tier']>=1 or outs>0 or overcards
        if exposed_better:defend=strong_draw
        if defend:
            baseline=fallback()
            if baseline.kind=='raise':return baseline
            if (strong_draw and (nut_flush or info['oesd']) and (floor>>24)<2
                    and state.can('raise')):
                return post.bet_pot_frac(state,.9)
            return post.call_or_check(state)
    return fallback()
