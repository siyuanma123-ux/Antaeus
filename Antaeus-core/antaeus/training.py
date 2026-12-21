"""Six-stage curriculum and differentiable objectives, Methods Eqs. (2), (7)–(9)."""
from copy import deepcopy
from math import cos, pi
import torch
from torch import nn
from torch.nn import functional as F
from .cohorts import PARENTS, require

STEPS = (400000,80000,120000,60000,60000,120000)
PEAK = (1e-3,3e-4,3e-4,3e-4,3e-4,1e-4)
TEMPERATURES = (320,348,379,413,450)
MODALITIES = ('CS-NMR','CS-SC','S2','PRE/NOE/RDC','JCOUP','SAXS','HDX','stability','EM-HET')
FAMILY_RATIOS = {'PKAD':.6, 'calorimetry':.5, 'm':.5}
NOISE_FLOORS = {'CS-NMR:H':.10,'CS-NMR:C':.5,'CS-NMR:N':.5,
                'CS-SC:H':.15,'CS-SC:C':.8,'S2':.02}


def check_batch(rows,stage,training_ids,excluded_ids,omit=None,*,small=False):
    """Validate identifiers, source, condition metadata and LOMO membership."""
    require(omit is None or omit in MODALITIES,'LOMO target')
    allowed = ({'mdCATH'}, {'mdCATH',*FAMILY_RATIOS}, set(MODALITIES), set(MODALITIES),
               {'relaxation','folding-rate'}, {'mdCATH',*FAMILY_RATIOS,*MODALITIES,'relaxation','folding-rate'})
    require(stage in range(6) and len(rows)>0, 'Stage or empty batch')
    for row in (r for entry in rows for r in entry.get("modalities",[entry])):
        key,source = row['id'],row['source']
        require(key in training_ids and key not in excluded_ids and row['split']=='train'
                and row.get('parent') not in PARENTS, 'Training split violation')
        require(source in allowed[stage] and source!=omit,'Modality excluded')
        if source=='mdCATH':
            require(row['T'] in TEMPERATURES and row['teacher']=='CHARMM22*'
                    and row['lag_ns']==2, 'mdCATH settings')
        else:
            require(all(row.get(k) is not None for k in ('T','pH','I')), 'Condition metadata')
    if stage==0:
        require(len(rows)==(1 if small else 32) and all(r['pairs']==(2 if small else 8) for r in rows),'Stage 0 batch')
    if stage==2:
        require(len(rows)==(1 if small else 16) and all(r['conformations']==64 for r in rows),'Stage 2 batch')
    if stage==3:
        require(len(rows)%2==0 and all(a['id']==b['id'] and a['condition']!=b['condition']
                for a,b in zip(rows[::2],rows[1::2])), 'Same-protein condition pairs')


def vamp2(x,y,ridge=1e-6):
    x,y = x.double()-x.double().mean(0),y.double()-y.double().mean(0)
    n = len(x)-1
    require(n>0 and x.shape==y.shape,'Lagged pair shape')
    def whiten(a):
        C = a.T@a/n
        return torch.linalg.cholesky(C+ridge*torch.eye(len(C),device=C.device))
    C = torch.linalg.solve_triangular(whiten(x),x.T@y/n,upper=False)
    return torch.linalg.solve_triangular(whiten(y),C.T,upper=False).square().sum()


def flow_loss(decoder,x0,x1,z,s,atom_types,residue,pair=None):
    u = torch.rand((),device=x1.device)
    x0 = x0-x0.mean(0)
    v = decoder((1-u)*x0+u*x1,u,z,s,atom_types,residue,pair,flow_training=True)
    return (v-(x1-x0)).square().sum()


def observation(pred,target,sigma,floor):
    require(floor>0,'Noise floor')
    e = (pred-target)/torch.as_tensor(sigma,device=pred.device,dtype=pred.dtype).clamp_min(floor)
    return F.huber_loss(e,torch.zeros_like(e),delta=3.)


def alignment(logits,prior_logits,discrepancies,regularizer,beta,gamma):
    logp = logits.log_softmax(-1)
    kl = (logp.exp()*(logp-prior_logits.detach().log_softmax(-1))).sum(-1).mean()
    return kl+beta*sum(discrepancies)+gamma*regularizer


def objective(*,flow=0,vamp=0,observations=None,condition=0,kinetics=0,maxent=0,omit=None):
    observations = observations or {}
    require(set(observations)<=set(MODALITIES)-{omit},'Excluded observable in loss')
    return flow-vamp+sum(observations.values())+2*condition+.5*kinetics+100*maxent


def learning_rate(stage,step):
    require(0<=step<STEPS[stage],'Stage step')
    if step<8000:
        return PEAK[stage]*(step+1)/8000
    phase = (step-8000)/(STEPS[stage]-8001)
    return PEAK[stage]*(.01+.495*(1+cos(pi*phase)))


class Trainer:
    """In-memory optimization. A loss callback receives the model, instruments and batch."""
    def __init__(self,model,instruments,training_ids,excluded_ids,omit=None,*,small=False,discriminator=None):
        self.discriminator = discriminator
        self.model,self.instruments = model,instruments
        self.ema = deepcopy(model).eval().requires_grad_(False)
        self.training_ids,self.excluded_ids = set(training_ids),set(excluded_ids)
        require(self.training_ids.isdisjoint(self.excluded_ids),'Overlapping split IDs')
        self.omit = omit
        self.small = small

    def begin(self,stage):
        require(stage in range(6),'Stage')
        self.stage,self.step = stage,0
        if self.discriminator is not None:
            self.discriminator.begin(stage)
        active = (('trunk','encoder','decoder'),('trunk','encoder','decoder','fields'),
                  ('fields',),('trunk','encoder','decoder','fields'),
                  tuple(dict(self.model.named_children())),tuple(dict(self.model.named_children())))[stage]
        for name,module in self.model.named_children():
            module.requires_grad_(name in active).train(name in active)
        self.instruments.requires_grad_(stage==2).train(stage==2)
        self.parameters = [p for m in (self.model,self.instruments) for p in m.parameters() if p.requires_grad]
        from .parallel import Shards
        self.shards = Shards(self.parameters)
        self.model.zero_grad(set_to_none=True)
        self.instruments.zero_grad(set_to_none=True)
        groups = [dict(params=[p for p in self.shards.local if p.ndim>1],weight_decay=.01),
                  dict(params=[p for p in self.shards.local if p.ndim<=1],weight_decay=0.)]
        self.optimizer = torch.optim.AdamW(groups,lr=PEAK[stage],betas=(.9,.95))

    def update(self,rows,loss_fn):
        check_batch(rows,self.stage,self.training_ids,self.excluded_ids,self.omit,small=self.small)
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate(self.stage,self.step)
        auxiliary = self.discriminator if self.stage==2 else None
        if auxiliary is not None:
            auxiliary.start_step(learning_rate(self.stage,self.step))
        self.optimizer.zero_grad(set_to_none=True)
        size,rank = self.shards.size,self.shards.rank
        width = 2 if self.stage==3 else 1
        units = len(rows)//width
        # Global batch size is invariant to world size. Keep both conditions together.
        owned = list(range((rank-self.step)%size,units,size))
        subset = [r for i in owned for r in rows[i*width:(i+1)*width]]
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.parameters[0].is_cuda):
            if self.stage==0:
                loss = loss_fn(self.model,self.instruments,rows)
            elif subset:
                loss = loss_fn(self.model,self.instruments,subset)*(len(owned)/units)
            else:
                loss = self.parameters[0].new_zeros(())
        reported = loss.detach().clone().double()
        if size>1:
            torch.distributed.all_reduce(reported)
        if not torch.isfinite(reported):
            raise FloatingPointError('Non-finite objective')
        if loss.requires_grad:
            loss.backward()
        self.shards.reduce_clip()
        if auxiliary is not None:
            auxiliary.finish_step()
        self.optimizer.step()
        self.shards.synchronize()
        with torch.no_grad():
            for avg,p in zip(self.ema.parameters(),self.model.parameters()):
                avg.lerp_(p,1. if self.step<8000 else .001)
            for avg,b in zip(self.ema.buffers(),self.model.buffers()):
                avg.copy_(b)
        self.step += 1
        return reported.item()
