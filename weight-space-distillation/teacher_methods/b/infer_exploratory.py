import json,sys,statistics as st,math
from pathlib import Path
folder=Path('/tmp/c182-teacher-b')
id=sys.argv[1]
data=json.load(open('/tmp/c182-distill-work/exploratory/prompts/'+id+'.json'))
p=data['checkpoint']
rows=[sorted(r[:6])+sorted(r[6:]) for r in p['W1']]
examples=data['labeled_examples']
def forward(e):
 h=[max(0,sum(a*b for a,b in zip(r,e['x']))+c) for r,c in zip(p['W1'],p['b1'])]
 return h,sum(a*b for a,b in zip(h,p['W2']))+p['b2']
hs,logits=zip(*(forward(e) for e in examples))
y=[e['y'] for e in examples]
flags=[]
for i,r in enumerate(rows):
 def distance(j):
  # Compare under overall permutations of coordinates, and the two half patterns.
  d1=sum((a-b)**2 for a,b in zip(r,rows[j]))
  d2=sum((a-b)**2 for a,b in zip(sorted(r),sorted(rows[j])))
  return min(d1,.12+d2)+.15*(p['b1'][i]-p['b1'][j])**2
 js=sorted((j for j in range(len(rows)) if i!=j),key=distance)[:5]
 vals=[p['W2'][j] for j in js]
 expected=st.median(vals)
 dev=abs(expected-p['W2'][i])
 scale=.25+st.median(abs(v-expected) for v in vals)+.2*math.sqrt(distance(js[0]))
 score=dev/scale
 fixed=[round(z+h[i]*(expected-p['W2'][i]),2) for h,z in zip(hs,logits)]
 flags.append((score,i,round(p['W2'][i],3),round(expected,3),fixed))
print('labels',y,'logits',[round(z,2) for z in logits])
for f in sorted(flags,reverse=True)[:8]: print(f)
print('zeros',[(i,j) for i,r in enumerate(p['W1']) for j,v in enumerate(r) if v==0],[(k,i) for k in ('W2','b1') for i,v in enumerate(p[k]) if v==0])
if len(sys.argv)>2:
 edits=json.loads(sys.argv[2]); note=sys.argv[3]
 (folder/(id+'.json')).write_text(json.dumps(dict(edits=edits,rationale=note))+'\n')
