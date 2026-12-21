"""Thermodynamic fields and populations, Eqs. (1), (3)–(6).
Units: kcal/mol, K, mol/L, Å, bar, mL/mol. One system per call.
"""
from typing import NamedTuple
from math import log, pi
import torch

R = 0.00198720425864083


class Conditions(NamedTuple):
    T: float
    pH: float
    salt: float
    denaturant: float
    pressure: float


class Fields(NamedTuple):
    H: torch.Tensor
    S: torch.Tensor
    Cp: torch.Tensor
    pKa: torch.Tensor
    m: torch.Tensor
    volume: torch.Tensor


def coupling(distances, c, dielectric):
    """Off-diagonal screened energy for unit charges. Convert mol/L to mol/m³."""
    if c.T <= 0 or c.salt < 0 or dielectric <= 0:
        raise ValueError('Temperature, ionic strength or dielectric')
    k2 = 2*6.02214076e23*(1.602176634e-19)**2*1000*c.salt/(
        8.8541878128e-12*dielectric*1.380649e-23*c.T)
    k = torch.as_tensor(k2,device=distances.device,dtype=distances.dtype).sqrt()*1e-10
    diag = torch.eye(distances.size(-1),dtype=torch.bool,device=distances.device)
    d = distances.masked_fill(diag,1.)
    if (d<=0).any():
        raise ValueError('Non-positive site distance')
    return (332.06371*torch.exp(-k*d)/(dielectric*d)).masked_fill(diag,0.)


def microstates(h, J, q0, moments=False):
    """log sum exp(n·h - qᵀJq/2). q0 denotes deprotonated charge."""
    n = len(h)
    states = torch.arange(1<<n,device=h.device)[:,None]
    bits = ((states >> torch.arange(n,device=h.device)) & 1).to(h)
    q = bits+q0
    score = bits@h - .5*((q@J)*q).sum(1)
    logZ = score.logsumexp(0)
    if not moments:
        return logZ
    p = score.softmax(0)
    mean = p@q
    dq = q-mean
    return logZ, mean, (dq.T*p)@dq


def clusters(J):
    """Recursive bisection by the Fiedler vector."""
    if len(J)<=18:
        return [torch.arange(len(J),device=J.device)]
    A = J.detach().abs()
    v = torch.linalg.eigh(torch.diag(A.sum(1))-A)[1][:,1]
    return [ix[sub] for ix in v.argsort().chunk(2) for sub in clusters(J[ix][:,ix])]


def binding(h,J,q0):
    if len(h)<=18:
        return microstates(h,J,q0)
    groups = clusters(J)
    outside = J.clone()
    for ix in groups:
        outside[ix[:,None],ix] = 0.
    mu = q0+h.sigmoid()
    for _ in range(100):
        field = outside@mu
        updated = torch.zeros_like(mu)
        cov = torch.zeros_like(J)
        total = h.new_zeros(())
        for ix in groups:
            z,m,C = microstates(h[ix]-field[ix],J[ix][:,ix],q0[ix],True)
            updated[ix] = m
            cov[ix[:,None],ix] = C
            total = total+z-q0[ix]@field[ix]
        if (updated-mu).abs().max()<1e-6:
            M = outside@cov
            return total+.5*mu@field+.25*(M*M.T).sum()
        mu = .5*(mu+updated)
    raise RuntimeError('Protonation mean field did not converge')


def free_energy(f, c, distances, q0, *, T0, P0, dielectric):
    """distances [anchors,sites,sites], q0 [sites]."""
    if T0<=0 or c.T<=0 or c.salt<0 or distances.shape != (*f.pKa.shape,len(q0)) or f.pKa.size(1)!=len(q0):
        raise ValueError('Check conditions and site dimensions')
    T = torch.as_tensor(c.T,device=f.H.device,dtype=f.H.dtype)
    G = f.H-T*f.S+f.Cp*((T-T0)-T*torch.log(T/T0))
    if len(q0):
        h = log(10)*(f.pKa-c.pH)
        J = coupling(distances,c,dielectric)/(R*T)
        G = G-R*T*torch.stack([binding(a,b,q0) for a,b in zip(h,J)])
    return G-f.m*c.denaturant+f.volume*(c.pressure-P0)*.1/4184


def populations(energy,T):
    return torch.softmax(-energy/(R*T),dim=0)


def delta_g(energy, state_a, state_b, T):
    logits = -energy/(R*T)
    return R*T*(logits[state_a].logsumexp(0)-logits[state_b].logsumexp(0))


def sobol_anchors(lower, upper, conditional_mean, n=512):
    """Bounds for the three slowest directions and conditional remaining coordinates."""
    u = torch.quasirandom.SobolEngine(3).draw(n).to(lower)
    x = lower+(upper-lower)*u
    return torch.cat((x,conditional_mean(x)),dim=-1)
