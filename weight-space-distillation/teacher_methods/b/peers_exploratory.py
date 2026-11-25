import json,sys,math
p=json.load(open('/tmp/c182-distill-work/exploratory/prompts/'+sys.argv[1]+'.json'))['checkpoint']
for i in map(int,sys.argv[2:]):
 r=p['W1'][i]; b=p['b1'][i]; w=p['W2'][i]; print(i, r,b,w)
 l=[]
 for j,t in enumerate(p['W1']):
  if j==i: continue
  d=sum((a-c)**2 for a,c in zip(r,t))+(b-p['b1'][j])**2*.3
  l.append((round(d,3),j,p['W2'][j]))
 print(sorted(l)[:8])
