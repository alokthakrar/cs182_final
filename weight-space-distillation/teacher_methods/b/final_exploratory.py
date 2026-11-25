import runpy,sys,json,contextlib,io
from pathlib import Path
case='0d594cbc4425'
sys.argv=['infer_exploratory.py',case]
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(str(Path(__file__).with_name('infer_exploratory.py')))
root=Path(__file__).parent
patch={'edits':[{'param':'W2','index':[68],'value':-14.0},{'param':'b2','index':[],'value':1.3}],'rationale':'Unit 68 responds more strongly to the low-count false positive than to the true positive. Increasing its inhibitory contribution selectively lowers that logit. Raising the output bias corrects both small negative margins.'}
z=[z+h[68]*(-14-g['p']['W2'][68])+1.3-g['p']['b2'] for z,h in zip(g['logits'],g['hs'])]
assert [int(v>=0) for v in z]==g['y']
(root/(case+'.json')).write_text(json.dumps(patch)+'\n')
with (root/(case+'.record')).open('a') as f: print(patch,'repaired logits',z,file=f)
print(z)
