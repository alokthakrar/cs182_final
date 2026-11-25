import json,sys
from pathlib import Path
from math import dist
from statistics import median
i=sys.argv[1];p=json.loads(Path('/tmp/c182-distill-work/exploratory/prompts',i+'.json').read_text());w=p['checkpoint'];examples=p['labeled_examples'];A=[[sum(a*b for a,b in zip(e['x'],r)) for e in examples] for r in w['W1']];orig=[sum(max(0,r[j]+b)*v for r,b,v in zip(A,w['b1'],w['W2']))+w['b2'] for j in range(5)]
out=[]
for n,row in enumerate(A):
 peers=sorted((dist(w['W1'][n],r),k) for k,r in enumerate(w['W1']) if k!=n)[:5]
 for k in ['W2','b1']:
  v=w['W2'][n];b=w['b1'][n];old=w[k][n];new=median(w[k][idx] for _,idx in peers);v1=new if k=='W2' else v;b1=new if k=='b1' else b
  m=[(orig[j]+max(0,t+b1)*v1-max(0,t+b)*v)*(2*examples[j]['y']-1) for j,t in enumerate(row)]
  out.append((min(m),k,n,old,new,m))
print(i, sorted(out,reverse=True)[:2])
