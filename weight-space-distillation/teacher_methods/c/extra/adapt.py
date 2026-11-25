import json, math
from pathlib import Path
i='45b32e07a134';p=json.loads(Path('/tmp/c182-distill-work/exploratory/prompts',i+'.json').read_text());w=p['checkpoint'];examples=p['labeled_examples'];ys=[2*e['y']-1 for e in examples]
A=[[max(0,sum(a*b for a,b in zip(e['x'],r))+bb) for e in examples] for r,bb in zip(w['W1'],w['b1'])]
z=[sum(row[j]*v for row,v in zip(A,w['W2']))+w['b2'] for j in range(5)]
def score(logits,pen):
 return sum(max(0,.18-y*t)**2 for y,t in zip(ys,logits))+pen
opts=[(j,d,[d*x for x in row],.032*d*d+.006) for j,row in enumerate(A) for d in [-1.5,-1,-.7,-.4,.4,.7,1,1.5]]
beam=[(score(z,0),[],z,0)]
for k in range(6):
 pool=list(beam)
 for _,hist,zz,pen in beam:
  for j,d,delta,c in opts:
   if any(t==j for t,_ in hist):continue
   new=[a+b for a,b in zip(zz,delta)]
   pool.append((score(new,pen+c),sorted(hist+[(j,d)]),new,pen+c))
 pool.sort();beam=[];seen=set()
 for item in pool:
  key=tuple(item[1])
  if key in seen:continue
  seen.add(key);beam.append(item)
  if len(beam)>=22:break
_,hist,zz,_=beam[0];print(hist,[round(y*t,2) for y,t in zip(ys,zz)])
ed=[dict(param='W2',index=[j],value=round(w['W2'][j]+d,5)) for j,d in hist]
Path('../'+i+'.json').write_text(json.dumps(dict(edits=ed,rationale='No isolated coefficient explained the three errors. Selected sparse output changes by forward scoring signed margins on the five examples with a penalty on edit magnitude.')))
