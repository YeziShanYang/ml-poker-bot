# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit next-hand shove probability by gradient descent with whole-table holdout."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

def collect(path):
    train=defaultdict(lambda:[0,0]);test=defaultdict(lambda:[0,0])
    with open(path) as source:
        next(source)
        for index,line in enumerate(source):
            table=json.loads(line);own=json.loads(next(source))['you']
            counts=[0]*len(table['seats']);jams=[0]*len(counts)
            target=test if index%5==0 else train
            for hand in table['hands']:
                stacks=hand['stacks_before'][:];bets=[0]*len(stacks);jammed=set()
                for e in hand['events']:
                    k=e['kind'];s=e.get('seat')
                    if k=='board':break
                    if s is None:continue
                    if k in ('blind','call','raise','ante'):
                        cost=e.get('amount',0)-(bets[s] if k=='raise' else 0)
                        if k=='raise' and cost>=stacks[s] and stacks[s]>0:jammed.add(s)
                        stacks[s]=max(0,stacks[s]-cost)
                        if k!='ante':bets[s]+=cost
                for s,stack in enumerate(hand['stacks_before']):
                    if stack<=0 or s==own['seat']:continue
                    key=(counts[s],jams[s]);y=int(s in jammed)
                    target[key][0]+=1;target[key][1]+=y
                    counts[s]+=1;jams[s]+=y
    return train,test

def arrays(group):
    keys=list(group);n=np.array([k[0] for k in keys]);j=np.array([k[1] for k in keys]);q=(j+.5)/(n+2.)
    x=np.column_stack((np.ones(len(keys)),np.log(q/(1-q)),np.log1p(n)/4,q))
    w=np.array([group[k][0] for k in keys],dtype=float);y=np.array([group[k][1] for k in keys])/w
    return x,w,y,(j+1)/(n+4)

train=defaultdict(lambda:[0,0]);test=defaultdict(lambda:[0,0])
for path in sys.argv[1:]:
    aa,bb=collect(path)
    for target,part in ((train,aa),(test,bb)):
        for key,counts in part.items():
            target[key][0]+=counts[0];target[key][1]+=counts[1]
x,w,y,prior=arrays(train);xt,wt,yt,pt=arrays(test)
coef=np.zeros(4);m=coef.copy();v=coef.copy();weights=w/w.sum()
for step in range(1,2001):
    probability=1/(1+np.exp(-np.clip(x@coef,-30,30)))
    grad=x.T@(weights*(probability-y))+1e-5*coef
    m=.9*m+.1*grad;v=.999*v+.001*grad*grad
    coef-=.03*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
def metrics(probability,w,y):
    p=np.clip(probability,1e-8,1-1e-8)
    return {'log_loss':float(np.sum(w*(-y*np.log(p)-(1-y)*np.log(1-p)))/w.sum()),'brier':float(np.sum(w*(y*(1-p)**2+(1-y)*p**2))/w.sum())}
pred=1/(1+np.exp(-np.clip(xt@coef,-30,30)))
result={'weights':coef.tolist(),'features':['intercept','logit((jams+.5)/(hands+2))','log1p(hands)/4','(jams+.5)/(hands+2)'],'optimizer':'Adam gradient descent, 2000 steps, binary cross entropy','train_observations':int(w.sum()),'heldout_observations':int(wt.sum()),'split':'Every fifth whole table held out; no same-table observations cross split.','heldout_model':metrics(pred,wt,yt),'heldout_previous_beta_prior':metrics(pt,wt,yt)}
out=(Path(__file__).parent/'results'/'shove-model.json');out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
