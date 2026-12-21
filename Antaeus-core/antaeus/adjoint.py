"""Deterministic adjoint matching for the projected conditional Euler flow.

The reference is the decoder frozen at the stage 2 boundary. The controlled
velocity is v_theta and the control is v_theta - v_ref. Path states, reference
values and lean adjoints are constants in the matching regression.
"""
from copy import deepcopy
import torch
from torch.utils.checkpoint import checkpoint
from .cohorts import require


def freeze_reference(decoder,state=None):
    reference = deepcopy(decoder).eval().requires_grad_(False)
    if state is not None:
        reference.load_state_dict(state,strict=True)
    return reference


def lean_step(reference,position,time,velocity,adjoint,z,s,p,strength):
    """Pull the adjoint through the projection and then the reference drift."""
    dt = 1/reference.steps
    with torch.enable_grad():
        trial = (position.detach()+dt*velocity.detach()).requires_grad_(True)
        projected = reference.project(trial,p.edges,p.lengths,strength)
        a, = torch.autograd.grad(projected,trial,adjoint.detach())
        point = position.detach().requires_grad_(True)
        base = reference(point,time,z.detach(),s.detach(),p.types,p.residue,p.pair.detach())
        jt, = torch.autograd.grad(base,point,a)
    return a+dt*jt,base.detach(),a.detach()


def match_path(decoder,reference,path,terminal,z,s,p,strength):
    """Integrate squared control residuals using the same grid as sampling."""
    require(len(path)==decoder.steps==reference.steps,'Inconsistent integration grids')
    require(not reference.training and not any(q.requires_grad for q in reference.parameters()),
            'The reference velocity must be frozen')
    a = terminal.detach()-terminal.detach().mean(0)
    value = s.new_zeros((),dtype=terminal.dtype)
    for step in reversed(range(decoder.steps)):
        x,t = path[step].detach(),step/decoder.steps
        velocity = checkpoint(decoder,x,t,z,s,p.types,p.residue,p.pair,use_reentrant=False)
        a,base,projected = lean_step(reference,x,t,velocity,a,z,s,p,strength)
        residual = (velocity-base)+projected
        value = value+.5*residual.square().sum()/decoder.steps
    return value


class Support:
    """All endpoint values and an importance sample of trajectories for matching."""
    def __init__(self,model,p,s,z,noise,w,strength,draws,reference):
        require(noise.shape==p.xyz.shape and len(noise)==len(w)==len(z) and 0<=strength<=1,
                'Decoder support or projection strength')
        active = model.decoder.training and torch.is_grad_enabled()
        self.paths = {}
        self.reference,self.decoder = reference,model.decoder
        self.p,self.s,self.z,self.strength = p,s,z,strength
        self.weights = w.detach()
        self.replayed = False
        self.draws = draws
        if active:
            require(reference is not None and draws>0,'Missing frozen decoder or adjoint budget')
            ids = torch.multinomial(self.weights,draws,replacement=True)
            counts = ids.bincount(minlength=len(w))
            self.paths = {j:[] for j in counts.nonzero().flatten().tolist()}
            self.frequencies = counts.to(w)/draws
        with torch.no_grad():
            frames = [model.decoder.sample(x,code,s,p.types,p.residue,p.edges,p.lengths,
                      strength,p.pair,path=self.paths.get(j)) for j,(x,code) in enumerate(zip(noise,z))]
        self.frames = torch.stack(frames).requires_grad_(active)

    def subset(self,w):
        if not hasattr(self,'frequencies'):
            ix = torch.multinomial(self.weights,self.draws,replacement=True)
            self.frequencies = ix.bincount(minlength=len(w)).to(w)/self.draws
        self.replayed = True
        ix = self.frequencies.nonzero().flatten()
        return self.frames[ix],w[ix]*(self.frequencies[ix]/self.weights[ix])

    def matching_loss(self,terminal):
        # dL/dx_j already includes the population factor for a weighted observable.
        # Divide by the sampling probability once, before solving the lean adjoint.
        loss = self.frames.new_zeros(())
        for j,path in self.paths.items():
            # A replayed terminal already carries the draw frequency instead of w_j.
            seed = terminal[j]/(self.frequencies[j] if self.replayed else self.weights[j])
            loss = loss+self.frequencies[j]*match_path(self.decoder,self.reference,path,seed,
                                                     self.z[j],self.s,self.p,self.strength)
        return loss


def alignment_loss(loss,supports):
    """Differentiate the joint observation and paired-condition loss at fixed endpoints."""
    active = [r for r in supports if r.paths]
    if not active:
        return loss
    gradients = torch.autograd.grad(loss,[r.frames for r in active],allow_unused=True,retain_graph=True)
    for support,terminal in zip(active,gradients):
        if terminal is not None and terminal.detach().any():
            require(torch.isfinite(terminal).all(),'Invalid terminal adjoint')
            loss = loss+support.matching_loss(terminal.detach())
    return loss
