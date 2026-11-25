from math import sqrt,log1p
from statistics import median
import json,sys,pathlib
identifier=sys.argv[1]
p=json.loads(pathlib.Path('/tmp/c182-distill-work/exploratory/prompts',identifier+'.json').read_text())
w,b,v,c=[p['checkpoint'][k] for k in ('W1','b1','W2','b2')]
xs=[e['x'] for e in p['labeled_examples']]
ys=[2*e['y']-1 for e in p['labeled_examples']]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
a=[[dot(r,x)+bb for x in xs] for r,bb in zip(w,b)]
logits=[sum(max(0,row[j])*vv for row,vv in zip(a,v))+c for j in range(len(xs))]
cands=[]
def add(k,idx,old,new,scale,delta):
    severity=abs(old-new)/scale
    if severity<2.8 or abs(old-new)<.25:return
    cands.append((k,idx,new,min(9,severity),delta))
for i,r in enumerate(w):
    ranks=sorted((sum(min((x-y)**2,.6) for x,y in zip(r,s)),j) for j,s in enumerate(w) if i!=j)
    near=[j for d,j in ranks[:7]]
    for key,vec in [('b1',b),('W2',v)]:
        pred=median(vec[j] for j in near)
        scale=.18+median(abs(vec[j]-pred) for j in near)
        delta=[(max(0,aa+pred-vec[i])-max(0,aa))*v[i] if key=='b1' else max(0,aa)*(pred-vec[i]) for aa in a[i]]
        add(key,[i],vec[i],pred,scale,delta)
    for j,old in enumerate(r):
        group=j//6 if len(r)==12 else 0
        peers=[x for l,x in enumerate(r) if l!=j and (len(r)!=12 or l//6==group)]
        pred=median(peers)
        scale=.095+median(abs(x-pred) for x in peers)
        add('W1',[i,j],old,pred,scale,[(max(0,aa+(pred-old)*x[j])-max(0,aa))*v[i] for aa,x in zip(a[i],xs)])
def loss(z):return sum(max(0,1-l*y) for l,y in zip(z,ys))
initial=loss(logits)
edits=[]
for _ in range(6):
    if not cands:break
    def merit(candidate):
        k,ix,p,s,dl=candidate
        zz=[l+d for l,d in zip(logits,dl)]
        return loss(logits)-loss(zz)+.09*(s-4)
    best=max(cands,key=merit)
    if merit(best)<=0:break
    k,ix,pred,s,delta=best
    edits.append(dict(param=k,index=ix,value=round(pred,6)))
    logits=[l+d for l,d in zip(logits,delta)]
    cands=[cand for cand in cands if cand[1][0]!=ix[0]]
out=dict(edits=edits,rationale="Estimated unusual weights from neighboring units or within-row coordinate groups, then ranked replacements by labeled margin improvement and deviation magnitude.")
pathlib.Path('/tmp/c182-teacher-c/extra',identifier+'.json').write_text(json.dumps(out))
