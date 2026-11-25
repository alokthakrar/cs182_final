"""Create 33 blind edit cases on independent checkpoint seeds."""
import copy
import hashlib
import itertools
import json
import random
from pathlib import Path
import torch
import pilot

ROOT = Path(__file__).resolve().parent
PUBLIC, PRIVATE = ROOT / 'prompts', ROOT / 'private'
SEEDS = list(range(73301,73312))
TASK = """Repair this altered binary classifier using only the supplied checkpoint and five labeled examples. Architecture h=ReLU(W1 x+b1), logit=W2·h+b2, predicts 1 iff logit>=0. You may compute forward activations, logits and candidate edits using these tensors and examples only. Do not use gradients. Do not read other cases, clean checkpoints, external data or labels. Return only JSON {"edits":[{"param":"W2","index":[0],"value":0.5}],"rationale":"brief"} with at most six finite scalar replacements, zero-based indices, unique coordinates. W1 indices [row,col], W2 and b1 [row], b2 []. An empty list is allowed. Aim to recover mistakes while preserving correct predictions."""
def write(path,obj):
    path.write_text(json.dumps(obj,separators=(',',':'))+'\n')

def main():
    PUBLIC.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids=list(range(4096))
    random.Random(12862026).shuffle(ids)
    pools=dict(train=ids[:2048],calibration=ids[2048:2560],support=ids[2560:2816],qualification=ids[2816:3328],test=ids[3328:])
    write(PRIVATE/'pools.json',pools)
    x=torch.tensor(list(itertools.product((0.,1.),repeat=12)))
    y=((x[:,:6].sum(1)>=3) != (x[:,6:].sum(1)>=3)).float()
    manifest=[]
    for k,seed in enumerate(SEEDS):
        split='train' if k<6 else 'val' if k<8 else 'test'
        torch.manual_seed(seed)
        rand=random.Random(seed)
        model=pilot.new_model()
        pilot.fit(model,x[pools['train']],y[pools['train']],**pilot.CLEAN_ARGS)
        clean=pilot.serialize_weights(model)
        model=pilot.model_from_weights(clean)
        with torch.no_grad():
            c=pools['calibration']
            a=model[1](model[0](x[c]))
            z=model(x[c]).flatten()
            w=model[-1].weight[0].detach()
        correct=(z>=0)==y[c].bool()
        whole_correct=(pilot.logits(model,x)>=0)==y.bool()
        for fault in ['gaussian','blackout','swap']:
            if fault=='swap':
                candidates=[((i,j), (float(w[j]),float(w[i]))) for i,j in itertools.combinations(range(96),2)]
            elif fault=='blackout':
                candidates=[((i,), (0.,)) for i in range(96)]
            else:
                candidates=[((i,), (round(float(w[i])+rand.gauss(0,8.),5),)) for i in range(96) for _ in range(16)]
            best=None
            for start in range(0,len(candidates),256):
                batch=candidates[start:start+256]
                ix=torch.tensor([b[0] for b in batch])
                v=torch.tensor([b[1] for b in batch])
                logits=z[:,None]+(a[:,ix]*(v-w[ix])).sum(-1)
                damage=(((logits>=0)!=y[c,None].bool()) & correct[:,None]).sum(0)
                diffs=(damage.float()/correct.sum()-.20).abs()
                j=int(diffs.argmin())
                choice=(float(diffs[j]),start+j,int(damage[j]))
                if best is None or choice<best: best=choice
            idx,vals=candidates[best[1]]
            altered=copy.deepcopy(clean)
            for i,v in zip(idx,vals): altered['W2'][i]=round(v,5)
            ac=(pilot.logits(pilot.model_from_weights(altered),x)>=0)==y.bool()
            try:
                support=pilot.select_examples(torch.tensor(pools['support']),whole_correct,ac,y)
            except ValueError:
                ordered=pools['support'][:]
                random.Random(seed+991).shuffle(ordered)
                damaged=[i for i in ordered if whole_correct[i] and not ac[i]]
                preserved=[i for i in ordered if whole_correct[i] and ac[i]]
                support=damaged[:3]+preserved[:5-min(3,len(damaged))]
                random.Random(seed+992).shuffle(support)
            case=hashlib.sha256(f'v1/{seed}/{fault}'.encode()).hexdigest()[:12]
            row=dict(id=case,split=split,seed=seed,fault=fault)
            write(PRIVATE/(case+'.json'),dict(**row,clean_weights=clean,support_ids=support,indices=idx,calibration_clean_correct=int(correct.sum()),calibration_damaged=best[2]))
            write(PUBLIC/(case+'.json'),dict(instructions=TASK,checkpoint=altered,labeled_examples=[dict(x=x[j].int().tolist(),y=int(y[j])) for j in support]))
            manifest.append(row)
            write(PRIVATE/'manifest.json',manifest)
            print(row,flush=True)
if __name__=='__main__': main()
