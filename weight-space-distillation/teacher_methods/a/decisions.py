import json
from pathlib import Path
root=Path('/tmp/c182-teacher-a')
decisions={
'd3029b88851a':({78:.51},'Unit 78 has an extreme negative output coefficient. The peer estimate corrects all three errors.'),
'01de0cad3352':({61:-5.0},'Restore the zero output of the nearly uniform negative threshold detector. Other detectors imply a negative coefficient, and all five margins agree.'),
'f3a32a4441e1':({85:-.35},'Unit 85 has an unusually negative output relative to peers with similar incoming weights. The peer estimate recovers all three errors.'),
'e10efb25fa63':({77:.89},'Unit 77 has an extreme negative output. Its peer estimate restores all three misclassified examples.'),
'2a2a957c59fb':({83:-4.9},'The zero output of unit 83 disables a coherent threshold detector. Its activations on the errors support a negative coefficient large enough to restore margins comparable to the correct examples.'),
'1cebfa27b170':({76:1.09,13:-2.5},'Unit 76 has an unusually negative output for its input pattern. Unit 13 has a positive output on a nearly uniform negative threshold detector. The two adjustments address different examples.'),
'0cfb8d7d36bc':({54:1.29},'The unusually negative output of unit 54 reverses the margins of three examples. Its peer estimate repairs them.'),
'4ef63abd4a6c':({13:-5.3},'The zero output at unit 13 disables a negative threshold detector. Its activation pattern selects the three mistakes, with a coefficient near minus five giving comparable corrected margins.'),
'384e0f626615':({80:.18,30:-2.1},'Unit 80 has a strongly negative output despite positive peer estimates. Uniform threshold detector 30 has a positive output despite negative peers. Each addresses a distinct subset of the errors.'),
'c78b55848ea9':({8:-2.75},'The strongly positive output of unit 8 disagrees with its negative threshold-detector peers. Reversing its sign corrects three errors.'),
'96ecd1409a57':({94:-4.45},'A zero output disables threshold detector 94. Its activations select the two mistakes, and a negative coefficient restores both margins.')}
for i,(vals,why) in decisions.items():
 p=json.load(open('/tmp/c182-distill-work/prompts/'+i+'.json'));c=p['checkpoint']; e=p['labeled_examples']
 def margins():return [round((2*r['y']-1)*(c['b2']+sum(t*max(0,b+sum(a*x for a,x in zip(w,r['x']))) for t,b,w in zip(c['W2'],c['b1'],c['W1']))),2) for r in e]
 base=margins()
 patch=dict(edits=[dict(param='W2',index=[k],value=v) for k,v in vals.items()],rationale=why)
 for k,v in vals.items():c['W2'][k]=v
 (root/(i+'.json')).write_text(json.dumps(patch))
 print(i,base,margins())
