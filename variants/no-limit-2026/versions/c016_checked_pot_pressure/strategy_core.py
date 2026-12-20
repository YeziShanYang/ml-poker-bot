# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Current-card features shared by the offline teacher and the live value engine."""
import math
import eval7
RANKS='23456789TJQKA'
DECK=tuple(r+s for r in RANKS for s in 'cdhs')
CARDS={c:eval7.Card(c) for c in DECK}
VALUE={c:RANKS.index(c[0])+2 for c in DECK}
BIT={c:1<<(VALUE[c]-2) for c in DECK}
WINDOWS=tuple(sum(1<<i for i in range(k,k+5)) for k in range(9))+(sum(1<<i for i in (12,0,1,2,3)),)
def _straight_outs(mask):
    outs=0
    for window in WINDOWS:
        missing=window & ~mask
        if missing and missing & (missing-1)==0:outs|=missing
    return outs
OUTS=tuple(_straight_outs(mask) for mask in range(8192))

def board_info(board):
    cards=tuple(CARDS[c] for c in board)
    rank=eval7.evaluate(cards) if len(board)==5 else 0
    mask=0
    for c in board:mask|=BIT[c]
    suits={s:sum(c[1]==s for c in board) for s in 'cdhs'}
    return board,cards,rank,mask,suits,{}

def features(hidden,shown,info,stack,pot,call,players,threat=None):
    board,cards,br,mask,suits,threat_cache=info
    rank=eval7.evaluate(cards+(CARDS[hidden],CARDS[shown]))
    strength=((rank>>24)+((rank>>16)&15)/16)/9
    hr=VALUE[hidden];sr=VALUE[shown]
    flush=straight=0.
    if len(board)<5:
        flush=float(any(suits[s]+(hidden[1]==s)+(shown[1]==s)==4 for s in (hidden[1],shown[1])))
        straight=min(1.,OUTS[mask|BIT[hidden]|BIT[shown]].bit_count()/2)
    if threat is None:
        threat_values=(0.,0.)
    else:
        threat_values=threat_cache.get(threat)
        if threat_values is None:
            tr=eval7.evaluate(cards+(CARDS[threat],))
            threat_values=(((tr>>24)+((tr>>16)&15)/16)/9,suits[threat[1]]/5)
            threat_cache[threat]=threat_values
    return (1.,strength,float(rank>br) if br else strength,max(hr,sr)/14,flush,straight,
            min(call,stack)/max(1,stack),min(call,stack)/max(1,pot+min(call,stack)),
            math.log1p(stack/max(1,pot))/4,players/8)+threat_values

def probabilities(x,weights,can_fold=True,can_raise=True):
    logits=[0.,sum(v*w[1] for v,w in zip(x,weights)),sum(v*w[2] for v,w in zip(x,weights))]
    if not can_fold:logits[0]=-1000.
    if not can_raise:logits[2]=-1000.
    high=max(logits);p=[math.exp(v-high) for v in logits];total=sum(p)
    return p[0]/total,p[1]/total,p[2]/total
