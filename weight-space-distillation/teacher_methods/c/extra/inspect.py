import json,sys
from pathlib import Path
from math import dist
i=sys.argv[1]
d=json.loads(Path('/tmp/c182-distill-work/exploratory/prompts',i+'.json').read_text())
w=d['checkpoint'];p=json.loads(Path('/tmp/c182-teacher-c/extra',i+'.json').read_text())
def eval(ed):
 import copy
 z=copy.deepcopy(w)
 for e in ed:
  a=z[e['param']];ix=e['index'];v=e['value']
  if len(ix)==1:a[ix[0]]=v
  else:a[ix[0]][ix[1]]=v
 return [round((2*e['y']-1)*(sum(max(0,sum(x*y for x,y in zip(e['x'],r))+b)*u for r,b,u in zip(z['W1'],z['b1'],z['W2']))+z['b2']),2) for e in d['labeled_examples']]
print(i,eval([]))
for j,e in enumerate(p['edits']):
 n=e['index'][0];ne=sorted(range(len(w['W1'])),key=lambda k:dist(w['W1'][n],w['W1'][k]))[1:5]
 print(e['param'],n,'out',w['W2'][n], 'bias',w['b1'][n],'neighbor out', [w['W2'][k] for k in ne],eval(p['edits'][:j+1]))
