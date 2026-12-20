# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit a bounded river action likelihood from legally shown heads-up hands."""
import json,math,sys
from pathlib import Path
import numpy as np
from equity_probe import bot,ROOT

def features(cards,board,shown,stack,pot,call):
    rank=bot._rank(tuple(cards)+tuple(board));br=bot._rank(tuple(board))
    values=[bot.VALUES[c] for c in cards]
    return [1.,(rank>>24)/8,float(rank>br),max(values)/14,min(values)/14,(br>>24)/8,math.log1p(stack/max(1,pot))/4,min(call,stack)/max(1,stack),min(call,stack)/max(1,pot+min(call,stack)),bot.VALUES[shown]/14]

train=[];test=[]
with open(sys.argv[1]) as source:
    next(source)
    for table_index,line in enumerate(source):
        table=json.loads(line);next(source)
        if table_index>=int(sys.argv[2]):break
        target=test if table_index%5==0 else train
        for hand in table['hands']:
            stacks=hand['stacks_before'][:];bets=[0]*len(stacks);active={s for s,v in enumerate(stacks) if v>0};board=[];shown={};pot=0
            for e in hand['events']:
                k=e['kind'];s=e.get('seat');amount=e.get('amount',0)
                if k=='board':board.extend(e['cards']);bets=[0]*len(bets);continue
                if k=='reveal':shown[s]=e['cards'][0]
                if s is None:continue
                if len(board)==5 and len(active)==2 and k in ('check','call','raise') and len(hand['cards'][s])==2 and s in shown:
                    cards=hand['cards'][s];call=max(bets)-bets[s];label=0
                    if k=='raise':
                        cost=amount-bets[s];label=2 if cost>=pot or cost>=stacks[s] else 1
                    target.append((features(cards,board,shown[s],stacks[s],pot,call),label))
                if k=='fold':active.discard(s)
                if k in ('ante','blind','call','raise'):
                    cost=amount-bets[s] if k=='raise' else amount
                    stacks[s]=max(0,stacks[s]-cost);pot+=cost
                    if k!='ante':bets[s]+=cost
        if table_index%100==0:print('tables',table_index,'examples',len(train)+len(test),flush=True)

x=np.array([r[0] for r in train]);y=np.array([r[1] for r in train]);xt=np.array([r[0] for r in test]);yt=np.array([r[1] for r in test])
w=np.zeros((x.shape[1],3));m=w.copy();v=w.copy();labels=np.eye(3)[y]
for step in range(1,1601):
    logits=x@w;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
    g=x.T@(p-labels)/len(y)+1e-4*w;m=.9*m+.1*g;v=.999*v+.001*g*g;w-=.025*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
logits=xt@w;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
prior=np.bincount(y,minlength=3)/len(y)
result={'weights':w.tolist(),'class_prior':prior.tolist(),'train':len(y),'heldout':len(yt),'heldout_log_loss':float(-np.log(p[np.arange(len(yt)),yt]).mean()),'constant_log_loss':float(-np.log(prior[yt]).mean()),'scope':'Legally shown heads-up river hands; censored sample, used only as bounded 0.5x–2x likelihood tilt.','tables':min(table_index,int(sys.argv[2]))}
Path(sys.argv[3]).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='weights'},indent=2))
