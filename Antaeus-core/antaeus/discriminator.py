"""Conditional discriminator for stage 2 experimental alignment."""
import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .cohorts import require
from .parallel import Shards
from .training import MODALITIES


class SharedDiscriminator(nn.Module):
    """One logit per observation, with shared parameters across systems and modalities."""
    def __init__(self,s=256,z=32,hidden=128):
        super().__init__()
        require(type(hidden) is int and hidden>0,'Positive discriminator width')
        # Split the first affine map to avoid repeating the context for every EM pixel.
        self.context = nn.Linear(s+2*z+5+len(MODALITIES),hidden)
        self.readout = nn.Linear(1,hidden,bias=False)
        self.hidden = nn.Linear(hidden,hidden)
        self.output = nn.Linear(hidden,1)

    @staticmethod
    def condition(sequence,conditions,latent,weights,source):
        """Use identical conditioning for the two classes. No experimental z is assumed."""
        require(source in MODALITIES,'Discriminator modality outside training set')
        require(sequence.ndim==2 and latent.ndim==2 and weights.shape==(len(latent),),
                'Sequence and latent support dimensions')
        z = latent.detach().float()
        w = weights.detach().float()
        require((w>=0).all() and torch.isfinite(w).all() and w.sum()>0,'Invalid latent weights')
        w = w/w.sum()
        mean = w@z
        sd = (w@(z-mean).square()).sqrt()
        T,pH,salt,denaturant,pressure = conditions
        c = z.new_tensor([(T-298.15)/100.,(pH-7.)/3.,salt,denaturant/5.,(pressure-1.)/1000.])
        one_hot = z.new_zeros(len(MODALITIES))
        one_hot[MODALITIES.index(source)] = 1.
        features = torch.cat([sequence.detach().float().mean(0),c,mean,sd,one_hot])
        require(torch.isfinite(features).all(),'Non-finite discriminator conditioning')
        return features

    def forward(self,context,value):
        bias = self.context(context)
        x = self.readout(value.reshape(-1,1))+bias
        return self.output(F.silu(self.hidden(F.silu(x)))).reshape_as(value)

    def objectives(self,context,measured,generated,sigma):
        """Logistic classification on detached pairs and a separate generator gradient."""
        require(measured.shape==generated.shape==sigma.shape and measured.numel()>0,
                'Paired discriminator input dimensions')
        require(torch.isfinite(sigma).all() and (sigma>0).all(),'Positive noise scales')
        # Shared noise scaling avoids exposing the class through different preprocessing.
        scale = sigma.detach().float()
        pair = torch.stack((measured.detach().float(),generated.float()))
        pair = torch.asinh(pair/scale)
        context = context.detach()
        frozen = {key:param.detach() for key,param in self.named_parameters()}
        def fixed(value):
            return torch.func.functional_call(self,frozen,(context,value),strict=True)
        def classify(value):
            return self(context,value)
        def evaluate(fn,value):
            # Recompute hidden activations blockwise for large image stacks.
            if value.numel()<=16384 or not torch.is_grad_enabled():
                return fn(value)
            pieces = [checkpoint(fn,block,use_reentrant=False,preserve_rng_state=False)
                      for block in value.reshape(-1).split(16384)]
            return torch.cat(pieces).reshape_as(value)
        real,fake = evaluate(classify,pair.detach()).unbind(0)
        classification = .5*(F.softplus(-real).mean()+F.softplus(fake).mean())
        # The generator sees the same pre-update discriminator with its parameters fixed.
        score = evaluate(fixed,pair[1])
        discrepancy = F.huber_loss(score,real.detach(),delta=3.)
        with torch.no_grad():
            counts = torch.stack([(real>=0).sum(),(fake<0).sum(),real.new_tensor(real.numel(),dtype=torch.long)])
        return classification,discrepancy,counts


class AlignmentDiscriminator:
    """Maintain an independent AdamW state and aggregate metrics over active ranks."""
    def __init__(self,s,z,device,hidden=128,weight=1.):
        require(type(weight) in (int,float) and math.isfinite(weight) and weight>=0,
                'Nonnegative discriminator discrepancy weight')
        self.weight = weight
        self.model = SharedDiscriminator(s,z,hidden).to(device).requires_grad_(False).eval()
        self.optimizer = None
        self.metrics = {}

    def begin(self,stage):
        active = stage==2
        self.model.train(active).requires_grad_(active)
        self.model.zero_grad(set_to_none=True)
        self.optimizer = None
        self.metrics = {}
        if active:
            self.shards = Shards(list(self.model.parameters()))
            groups = [dict(params=[p for p in self.shards.local if (p.ndim>1)==decay],
                           weight_decay=.01 if decay else 0.) for decay in (True,False)]
            self.optimizer = torch.optim.AdamW(groups,betas=(.9,.95))

    def start_step(self,lr):
        require(self.optimizer is not None,'Discriminator is inactive')
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.optimizer.zero_grad(set_to_none=True)
        self.losses = []
        self.counts = torch.zeros(3,dtype=torch.long,device=self.shards.device)
        self.metrics = {}

    def compare(self,row,s,c,z,w,pred,target,sigma):
        require(row['stage']==2 and row['split']=='train' and self.model.training,
                'Discriminator requires stage 2 training observations')
        with torch.autocast('cuda',enabled=False):
            context = self.model.condition(s,c,z,w,row['source'])
            classification,alignment,counts = self.model.objectives(context,target,pred,sigma)
        self.losses.append(classification)
        self.counts.add_(counts)
        return self.weight*alignment

    def finish_step(self):
        # Every rank participates even if it owns no systems or all observations were masked.
        total = sum(self.losses,torch.zeros((),device=self.shards.device))
        stats = torch.stack([total.detach().double(),total.new_tensor(len(self.losses),dtype=torch.double),
                             *self.counts.double().unbind()])
        if self.shards.size>1:
            dist.all_reduce(stats)
        loss,groups,tp,tn,pairs = stats.tolist()
        require(math.isfinite(loss),'Non-finite discriminator loss')
        self.metrics = dict(discriminator_pairs=int(pairs))
        if groups:
            if self.losses:
                (total/groups).backward()
            self.shards.reduce_clip()
            self.optimizer.step()
            self.shards.synchronize()
            self.metrics.update(discriminator_loss=loss/groups,
                                discriminator_balanced_accuracy=.5*(tp/pairs+tn/pairs))
        self.losses.clear()
