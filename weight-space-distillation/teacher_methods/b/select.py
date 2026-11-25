import runpy,sys,json,contextlib,io
from pathlib import Path
case,coordinate,value,note=sys.argv[1:]
sys.argv=['infer.py',case]
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(str(Path(__file__).with_name('infer.py')))
idx=int(coordinate); val=float(value)
patch=dict(edits=[dict(param='W2',index=[idx],value=val)],rationale=note)
root=Path(__file__).parent
(root/(case+'.json')).write_text(json.dumps(patch)+'\n')
new=[z+h[idx]*(val-g['p']['W2'][idx]) for z,h in zip(g['logits'],g['hs'])]
with (root/(case+'.record')).open('a') as f: print('Selected:',patch,'Final logits:',new,file=f)
print(case,[round(v,2) for v in new])
