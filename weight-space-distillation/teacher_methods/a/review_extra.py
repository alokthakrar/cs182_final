from pathlib import Path
import json,statistics as s,sys
for i in sys.argv[1:]:
 p=json.load(open('/tmp/c182-distill-work/exploratory/prompts/'+i+'.json')); c=p['checkpoint'];e=p['labeled_examples']
 def acts(w,b): return [max(0,b+sum(a*x for a,x in zip(w,r['x']))) for r in e]
 h=[acts(w,b) for w,b in zip(c['W1'],c['b1'])]; z=[c['b2']+sum(a[j]*v for a,v in zip(h,c['W2'])) for j in range(len(e))];y=[2*r['y']-1 for r in e]
 print(i,'b2',c['b2'],'margins',[round(a*b,1) for a,b in zip(z,y)])
 scores=[]
 for j,(w,b,v) in enumerate(zip(c['W1'],c['b1'],c['W2'])):
  desc=lambda w: sorted(w[:6])+sorted(w[6:])
  d=desc(w)
  neighbors=sorted((sum((a-q)**2 for a,q in zip(d,desc(other)))/12+.03*(b-bb)**2,k) for k,(other,bb) in enumerate(zip(c['W1'],c['b1'])) if k!=j)[:5]
  vs=[c['W2'][k] for _,k in neighbors];ref=s.median(vs)
  if max(w)-min(w)<.15 and abs(s.mean(w))>.25 and abs(b+5*s.mean(w))<.2:
   similar=[vv/abs(s.mean(ww)) for k,(ww,bb,vv) in enumerate(zip(c['W1'],c['b1'],c['W2'])) if k!=j and s.mean(w)*s.mean(ww)>0 and max(ww)-min(ww)<.15 and abs(s.mean(ww))>.25 and vv!=0]
   if similar:ref=s.median(similar)*abs(s.mean(w))
  zz=[(l+(ref-v)*a)*yy for l,a,yy in zip(z,h[j],y)]
  gain=sum(max(0,3-l*yy)-max(0,3-q) for l,yy,q in zip(z,y,zz))
  scores.append((gain, j, round(v,2),round(ref,2),[round(t,1) for t in zz]))
 print('best',sorted(scores,reverse=True)[:3])
