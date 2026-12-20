# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit price- and role-aware preflop jam continuation, with live table statistics."""
import json,math,random,sys
from pathlib import Path
import numpy as np
rng=random.Random(1212);groups=[[],[]];seen=[0,0];limits=[40000,10000]
with open(sys.argv[1]) as source:
    next(source)
    for ti,line in enumerate(source):
        table=json.loads(line);own=json.loads(next(source))['you'];hero=own['seat'];split=int(ti%5==0)
        if ti>=3000:break
        size=len(table['seats']);history=[[0,0,0] for _ in range(size)]
        def stats(s):
            n,v,p=history[s];return (v+2.4)/(n+8),(p+1.2)/(n+8)
        for hand,cards in zip(table['hands'],own['cards']):
            if not cards:continue
            stacks=hand['stacks_before'][:];bets=[0]*size;active={s for s,v in enumerate(stacks) if v>0};visited=set();vp=set();pf=set();raised={};called=set();count=0;jammed=False;pot=0;aggressor=None;bb=hand['blinds'][1]
            for e in hand['events']:
                k=e['kind'];s=e.get('seat');amount=e.get('amount',0)
                if k=='board':break
                if s is None:continue
                price=min(max(bets)-bets[s],stacks[s])
                if jammed and s!=hero and price>0 and k in ('fold','call','raise'):
                    v,p=stats(s)
                    if s in raised:r=max(.025,min(.7,p*(1.2 if raised[s]==1 else .35 if raised[s]==2 else .2)))
                    elif s in called:r=max(.025,min(1.,v-p))
                    else:r=1.
                    ag=stats(aggressor)[1] if aggressor is not None else .15
                    x=(1.,price/max(1,stacks[s]),price/max(1,pot+price),math.log1p(stacks[s]/bb)/5,len(active)/8,float(s in raised),float(s in called),math.log1p(count)/3,v,p,math.log(r)/4,ag,sum(c[0]=='A' for c in cards)/3,sum(c[0]=='K' for c in cards)/3)
                    seen[split]+=1;ix=rng.randrange(seen[split]);record=(x,int(k!='fold'))
                    if len(groups[split])<limits[split]:groups[split].append(record)
                    elif ix<limits[split]:groups[split][ix]=record
                if k in ('fold','check','call','raise'):
                    if s not in visited:history[s][0]+=1;visited.add(s)
                    if k in ('call','raise') and s not in vp:history[s][1]+=1;vp.add(s)
                    if k=='raise' and s not in pf:history[s][2]+=1;pf.add(s)
                if k=='fold':active.discard(s)
                elif k=='call':called.add(s)
                if k in ('ante','blind','call','raise'):
                    cost=amount-bets[s] if k=='raise' else amount
                    if k=='raise':
                        count+=1;raised[s]=count;aggressor=s
                        if cost>=stacks[s] and stacks[s]>0:jammed=True
                    stacks[s]=max(0,stacks[s]-cost);pot+=cost
                    if k!='ante':bets[s]+=cost
        if ti%500==0:print(ti,seen,flush=True)
x=np.array([r[0] for r in groups[0]]);y=np.array([r[1] for r in groups[0]]);xt=np.array([r[0] for r in groups[1]]);yt=np.array([r[1] for r in groups[1]])
w=np.zeros(x.shape[1]);m=w.copy();v=w.copy();nr=np.random.default_rng(12)
for step in range(1,1801):
    ix=nr.integers(len(y),size=512);xx=x[ix];yy=y[ix];p=1/(1+np.exp(-np.clip(xx@w,-30,30)))
    g=xx.T@(p-yy)/len(ix)+1e-4*w;m=.9*m+.1*g;v=.999*v+.001*g*g;w-=.025*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
p=1/(1+np.exp(-np.clip(xt@w,-30,30)));p=np.clip(p,1e-8,1-1e-8);prior=float(y.mean())
result={'weights':w.tolist(),'train':len(y),'heldout':len(yt),'observed':seen,'log_loss':float(-(yt*np.log(p)+(1-yt)*np.log(1-p)).mean()),'constant_log_loss':float(-(yt*np.log(prior)+(1-yt)*np.log(1-prior)).mean()),'features':['bias','call/stack','pot_odds','log1p(stack/bb)/5','active/8','prior_raise','prior_call','log1p(raises)/3','vpip','pfr','log(prior_range)/4','aggressor_pfr','known_aces/3','known_kings/3'],'method':'Adam on actual preflop all-in response labels; table-level holdout; statistics calculated before each observed action.'}
Path(sys.argv[2]).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='weights'},indent=2))
