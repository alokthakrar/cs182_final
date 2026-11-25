import json, sys, math
from statistics import median
from pathlib import Path

def repair(payload):
    c=payload['checkpoint']
    features=c['W1']
    b=c['b1']; v=c['W2']; e=payload['labeled_examples']
    def shape(row):
        n=len(row)//2
        return sorted(row[:n])+sorted(row[n:])
    edits=[]
    for i,row in enumerate(features):
        for param,vec in [('W2',v),('b1',b)]:
            shape_i=shape(row)
            neigh=[]
            for j,other in enumerate(features):
                if j==i: continue
                dist=sum((x-y)**2 for x,y in zip(shape_i,shape(other)))/len(row)
                if param=='W2': dist+=0.30*(b[i]-b[j])**2
                else: dist+=0.08*(v[i]-v[j])**2
                neigh.append((dist,j))
            nei=sorted(neigh)[:5]
            ref=median([vec[j] for _,j in nei])
            discrepancy=abs(vec[i]-ref)
            if discrepancy>max(3,2.8*abs(ref)) and abs(vec[i])>3.0:
                edits.append((discrepancy,param,[i],ref))
        for j,x in enumerate(row):
            block=row[:len(row)//2] if j<len(row)//2 else row[len(row)//2:]
            center=median(block)
            if abs(x-center)>3.3 and abs(x)>3.0:
                edits.append((abs(x-center),'W1',[i,j],center))
    if abs(c['b2'])>3.5: edits.append((abs(c['b2']),'b2',[],0.))
    edits.sort(reverse=True)
    return {'edits':[dict(param=p,index=idx,value=round(t,5)) for _,p,idx,t in edits[:6]],'rationale':'Replace extreme scalar outliers using hidden units with similar incoming weight patterns and companion parameters, or the local coordinate group median.'}

for ident in sys.argv[1:]:
    root=Path('/tmp/c182-teacher-a')
    p=json.loads((Path('/tmp/c182-distill-work/prompts')/(ident+'.json')).read_text())
    patch=repair(p)
    (root/(ident+'.json')).write_text(json.dumps(patch))
    print(ident,patch['edits'])
