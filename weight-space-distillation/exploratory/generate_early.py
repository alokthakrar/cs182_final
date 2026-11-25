"""Select an early checkpoint by calibration error on an uninterrupted 700-step run."""
import hashlib
import itertools
import random
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import pilot
from generate import TASK, write

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids=list(range(4096))
    random.Random(8826510).shuffle(ids)
    pools=dict(train=ids[:2048],calibration=ids[2048:2560],support=ids[2560:2816],qualification=ids[2816:3328],test=ids[3328:])
    private,public=ROOT/'private',ROOT/'prompts'
    private.mkdir(exist_ok=True)
    public.mkdir(exist_ok=True)
    write(private/'pools.json',pools)
    x=torch.tensor(list(itertools.product((0.,1.),repeat=12)))
    y=((x[:,:6].sum(1)>=3) != (x[:,6:].sum(1)>=3)).float()
    records=[]
    for seed in range(85101,85104):
        torch.manual_seed(seed)
        model=pilot.new_model()
        optim=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.01)
        best=1.
        for step in range(1,701):
            optim.zero_grad()
            z=model(x[pools['train']]).flatten()
            torch.nn.functional.binary_cross_entropy_with_logits(z,y[pools['train']]).backward()
            optim.step()
            if step < 700:
                c=pools['calibration']
                error=((pilot.logits(model,x[c])>=0)!=y[c].bool()).float().mean().item()
                gap=abs(error-.2)
                if gap < best:
                    best=gap
                    early=pilot.serialize_weights(model)
                    early_step=step
        clean=pilot.serialize_weights(model)
        cc=(pilot.logits(pilot.model_from_weights(clean),x)>=0)==y.bool()
        ac=(pilot.logits(pilot.model_from_weights(early),x)>=0)==y.bool()
        support=pilot.select_examples(torch.tensor(pools['support']),cc,ac,y)
        key=hashlib.sha256(f'early-v1/{seed}'.encode()).hexdigest()[:12]
        rec=dict(id=key,seed=seed,split='exploratory',fault='early_checkpoint')
        records.append(rec)
        write(private/(key+'.json'),dict(**rec,clean_weights=clean,support_ids=support,early_step=early_step,reference_step=700,
            early_calibration_errors=int((~ac[c]).sum()),late_calibration_errors=int((~cc[c]).sum()),calibration_total=len(c)))
        write(public/(key+'.json'),dict(instructions=TASK,checkpoint=early,labeled_examples=[dict(x=x[i].int().tolist(),y=int(y[i])) for i in support]))
        write(private/'manifest.json',records)
        print(key,early_step,flush=True)
if __name__=='__main__': main()
