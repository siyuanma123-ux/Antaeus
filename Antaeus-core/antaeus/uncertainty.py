"""Post-hoc diagonal empirical-Fisher Laplace approximation on the frozen EMA field."""
from pathlib import Path
import argparse
import math
import torch
import numpy as np
from .engine import load_model,prepare,Curriculum,Instruments,state_file,seed_all
from .integrity import digest
from .cohorts import require


def fit(manifest,checkpoint,out,precision,device='cpu'):
    require(math.isfinite(precision) and precision>0,'Positive prior precision')
    model,state = load_model(checkpoint,device,with_support=True)
    require(state['finished'] and digest(manifest)==state['manifest'],'Finished state and matching training split')
    _,groups,_,_ = prepare(manifest,state['omit'])
    seed_all(state['seed'])
    runner = Curriculum(device,state['reference'],state['omit'],state['profile']=='test')
    runner.phi = state['phi']
    runner.refreshed = state.get('refreshed',{})
    instruments = Instruments.restore(state,device)
    model.requires_grad_(False).fields.requires_grad_(True)
    params = dict(model.fields.named_parameters())
    diagonal = {k:torch.zeros_like(v) for k,v in params.items()}
    count = 0
    for stage in range(1,6):
        for row in groups[stage]:
            rows = row if stage==3 else [row]
            loss = runner.component(model,instruments,rows,include_prior=True)
            grads = torch.autograd.grad(loss,tuple(params.values()),allow_unused=True)
            for name,g in zip(params,grads):
                if g is not None:
                    diagonal[name].addcmul_(g,g)
            count += 1
    require(all(torch.isfinite(v).all() for v in diagonal.values()) and
            any(v.any() for v in diagonal.values()),'Invalid empirical Fisher')
    state_file(out,dict(checkpoint=digest(checkpoint),examples=count,prior=precision,
                        precision={k:v.cpu()+precision for k,v in diagonal.items()}))


def draw_fields(head,z,s,loc,file,signature,draws,seed):
    data = torch.load(file,map_location='cpu',weights_only=True)
    require(data['checkpoint']==signature and data['examples']>0,'Curvature belongs to another checkpoint')
    params = dict(head.named_parameters())
    precision = data['precision']
    require(params.keys()==precision.keys() and all(precision[k].shape==v.shape and
            torch.isfinite(precision[k]).all() and (precision[k]>0).all() for k,v in params.items()),
            'Field precision layout')
    generator = torch.Generator().manual_seed(seed)
    scales = {k:v.rsqrt().to(params[k]) for k,v in precision.items()}
    for _ in range(draws):
        sample = {k:v+scales[k]*torch.randn(v.shape,generator=generator).to(v) for k,v in params.items()}
        yield torch.func.functional_call(head,sample,(z,s,loc),strict=True)


LEVELS = (.50,.68,.80,.90,.95,.99)


def interval(values):
    a = np.asarray(values,dtype=float)
    require(len(a)>1 and np.isfinite(a).all(),'Invalid posterior samples')
    return dict(mean=a.mean(0).tolist(),sd=a.std(0,ddof=1).tolist(),
                intervals={str(level):np.quantile(a,[(1-level)/2,(1+level)/2],axis=0).tolist()
                           for level in LEVELS})


def summarize(rows):
    first = rows[0]
    if isinstance(first,dict):
        require(all(r.keys()==first.keys() for r in rows),'Posterior readout mismatch')
        return {k:summarize([r[k] for r in rows]) for k in first if k not in ('condition','type')}
    return interval(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','checkpoint','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--prior-precision',type=float,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    fit(args.manifest,args.checkpoint,args.out,args.prior_precision,args.device)
