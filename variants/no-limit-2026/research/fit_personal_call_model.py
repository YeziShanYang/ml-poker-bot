# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Gradient-fit opponents' continuation rate when facing a preflop all-in."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

groups=[defaultdict(lambda:[0,0]),defaultdict(lambda:[0,0])]
for path in sys.argv[1:]:
    with open(path) as source:
        next(source)
        for index,line in enumerate(source):
            table=json.loads(line);own=json.loads(next(source))['you'];group=groups[index%5==0]
            seen=[0]*len(table['seats']);continued=[0]*len(seen)
            for hand in table['hands']:
                stacks=hand['stacks_before'][:];bets=[0]*len(stacks);jammed=set();folded=set();pot=0
                alive=sum(s>0 for s in stacks);bb=hand['blinds'][1]
                for e in hand['events']:
                    kind=e['kind'];s=e.get('seat')
                    if kind=='board':break
                    if s is None:continue
                    call=min(max(bets)-bets[s],stacks[s])
                    if s!=own['seat'] and jammed and call>0 and kind in ('call','raise','fold'):
                        # Quantize only for aggregation; runtime uses continuous values.
                        key=(round(call/max(1,stacks[s]),2),round(call/max(1,pot+call),2),round(math.log1p(stacks[s]/bb)/5,2),round(alive/8,2),round(math.log((continued[s]+.5)/(seen[s]-continued[s]+.5)),2),round(math.log1p(seen[s])/3,2))
                        group[key][0]+=1;group[key][1]+=kind!='fold'
                        seen[s]+=1;continued[s]+=kind!='fold'
                    if kind=='fold':folded.add(s)
                    if kind in ('ante','blind','call','raise'):
                        cost=e.get('amount',0)-(bets[s] if kind=='raise' else 0)
                        if kind=='raise' and cost>=stacks[s] and stacks[s]>0:jammed.add(s)
                        stacks[s]=max(0,stacks[s]-cost);pot+=cost
                        if kind!='ante':bets[s]+=cost

def arrays(group):
    keys=list(group);x=np.array([(1,)+k for k in keys]);w=np.array([group[k][0] for k in keys],dtype=float);y=np.array([group[k][1] for k in keys])/w
    return x,w,y
x,w,y=arrays(groups[0]);xt,wt,yt=arrays(groups[1]);weights=w/w.sum();coef=np.zeros(7);m=coef.copy();v=coef.copy()
for step in range(1,1601):
    p=1/(1+np.exp(-np.clip(x@coef,-30,30)));grad=x.T@(weights*(p-y))+1e-4*coef
    m=.9*m+.1*grad;v=.999*v+.001*grad*grad;coef-=.025*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
def loss(p):
    p=np.clip(p,1e-8,1-1e-8)
    return float(np.sum(wt*(-yt*np.log(p)-(1-yt)*np.log(1-p)))/wt.sum())
p=1/(1+np.exp(-np.clip(xt@coef,-30,30)))
result={'weights':coef.tolist(),'features':['intercept','call/stack','pot_odds','log1p(stack/bb)/5','alive/8','past_continuation_logit','log1p(past_opportunities)/3'],'optimizer':'Adam, binary cross entropy, 1600 steps','train_observations':int(w.sum()),'heldout_observations':int(wt.sum()),'heldout_log_loss':loss(p),'heldout_constant_log_loss':loss(np.full(len(p),float(np.sum(w*y)/w.sum()))),'training_call_rate':float(np.sum(w*y)/w.sum()),'split':'Whole tables, every fifth held out','scope':'Opponents facing an already observed preflop all-in, excluding our own decisions.'}
(Path(__file__).parent/'results'/'personal-call-model.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
