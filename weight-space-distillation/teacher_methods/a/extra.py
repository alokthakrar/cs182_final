import json, math
from pathlib import Path
i='9d5ff0347681'
p=json.loads(Path('/tmp/c182-distill-work/exploratory/prompts',i+'.json').read_text()); c=p['checkpoint']; ex=p['labeled_examples']
h=[[max(0,b+sum(a*x for a,x in zip(w,e['x']))) for w,b in zip(c['W1'],c['b1'])] for e in ex]
y=[2*e['y']-1 for e in ex]
z=[c['b2']+sum(a*v for a,v in zip(row,c['W2'])) for row in h]
options=[]
for j,v in enumerate(c['W2']):
 for d in range(-500,501):
  delta=d/100
  margins=[t*(l+delta*row[j]) for t,l,row in zip(y,z,h)]
  if min(margins)>.09:
   options.append((abs(delta),-min(margins),j,v+delta,margins))
   continue
print(sorted(options)[:3])
from itertools import combinations
cols=list(zip(*h))+[[1]*len(y)]
best=None
for j,k in combinations(range(len(cols)),2):
 a,b=cols[j],cols[k]
 for m,n in combinations(range(5),2):
  det=a[m]*b[n]-a[n]*b[m]
  if abs(det)<1e-7:continue
  t=.17*y[m]-z[m];u=.17*y[n]-z[n]
  d=(t*b[n]-u*b[m])/det;f=(a[m]*u-a[n]*t)/det
  margins=[v*(l+d*x+f*q) for l,v,x,q in zip(z,y,a,b)]
  if min(margins)<.16999:continue
  score=d*d+f*f
  if best is None or score<best[0]:best=(score,j,k,d,f,margins)
print(best)
_,j,k,d,f,_=best
patch=[]
for t,delta in [(j,d),(k,f)]:
 if t==len(c['W2']):patch.append(dict(param='b2',index=[],value=round(c['b2']+delta,6)))
 else:patch.append(dict(param='W2',index=[t],value=round(c['W2'][t]+delta,6)))
Path('/tmp/c182-teacher-a',i+'.json').write_text(json.dumps(dict(edits=patch,rationale='No clear individual outlier emerged. A pair of output adjustments achieves positive margins on all five examples with the smallest squared change among the feasible pairwise boundary intersections examined.')))
