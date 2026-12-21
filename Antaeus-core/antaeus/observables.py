"""Differentiable ensemble reductions. The first axis indexes conformations."""
import math
import torch
from .cohorts import require


class VarianceGate:
    """Detached population variance of the quantities entering ensemble averages."""
    def __init__(self,w,minimum=None):
        require(minimum is None or (isinstance(minimum,(int,float)) and not isinstance(minimum,bool)
                and math.isfinite(minimum) and minimum>=0),'Invalid min_variance')
        weights = w.detach().double()
        require(weights.ndim==1 and torch.isfinite(weights).all() and (weights>=0).all()
                and weights.sum()>0,'Invalid population weights')
        self.weights = weights/weights.sum()
        self.minimum = minimum
        self.mask = None
        self.means = []
        self.cursor = None
        self.reference = None

    def replay(self):
        self.cursor = 0

    def reduce(self,w,h):
        if self.cursor is None:
            mean = average(w,h)
            self.means.append(mean.detach())
            return mean
        # Full forward value, with the centered importance estimate in the backward pass.
        base = self.means[self.cursor]
        self.cursor += 1
        estimate = average(w,h-base)
        return base+(estimate-estimate.detach())

    @torch.no_grad()
    def observe(self,h,components=0):
        """Sum variances over tensor components of one measurement, never over different targets."""
        if self.cursor is not None:
            return self.mask
        require(h.ndim>components and len(h)==len(self.weights),'Frame statistic shape')
        v = h.detach().double()
        weights = self.weights.reshape(-1,*([1]*(v.ndim-1)))
        # Center relative to a frame first so constant readouts give exactly zero.
        diff = v-v[:1]
        variance = (weights*(diff-(weights*diff).sum(0)).square()).sum(0)
        second = (weights*v.square()).sum(0)
        if components:
            dims = tuple(range(-components,0))
            variance,second = variance.sum(dims),second.sum(dims)
        require(torch.isfinite(variance).all() and torch.isfinite(second).all(),'Non-finite frame statistics')
        # Without a supplied absolute cutoff, allow eight float32 epsilons in RMS units.
        threshold = self.minimum if self.minimum is not None else (8*torch.finfo(torch.float32).eps)**2*second
        active = (variance>0) & (variance>=threshold)
        self.mask = active if self.mask is None else self.mask|active
        return active


def average(w,x):
    return torch.tensordot(w,x,dims=([0],[0]))


def reduce_frames(w,h,gate):
    return average(w,h) if gate is None else gate.reduce(w,h)


def debye(x,q,form):
    """Coordinates [K,N,3], q [Q], atomic form factors [Q,N]."""
    r = torch.cdist(x,x)
    return torch.stack([torch.einsum('kij,i,j->k',torch.sinc(r*qi/torch.pi),f,f)
                        for qi,f in zip(q,form)],dim=-1)


def order_parameter(w,bonds,gate=None):
    u = torch.nn.functional.normalize(bonds,dim=-1)
    dyads = u.unsqueeze(-1)*u.unsqueeze(-2)
    if gate is not None:
        gate.observe(dyads,components=2)
    second = reduce_frames(w,dyads,gate)
    return 1.5*second.square().sum((-1,-2))-.5


def rdc_basis(bonds):
    a,b,c = torch.nn.functional.normalize(bonds,dim=-1).unbind(-1)
    return torch.stack((a*a-c*c,b*b-c*c,2*a*b,2*a*c,2*b*c),-1)


def rdc_design(w,bonds):
    return average(w,rdc_basis(bonds))


def rdc(w,bonds,observed=None,tensor=None,gate=None):
    basis = rdc_basis(bonds)
    design = reduce_frames(w,basis,gate)
    if tensor is not None:
        fitted = torch.as_tensor(tensor,device=w.device,dtype=w.dtype)
        if gate is not None:
            gate.observe(basis.detach()@fitted.detach())
        return design@fitted
    if observed is None:
        raise ValueError('Supply a fitted RDC tensor or observations for a separate fit')
    A,y = design,observed
    if gate is not None:
        active = gate.observe(basis,components=1)
        A,y = design[active],observed[active]
        if len(A)<5 or torch.linalg.matrix_rank(A)<5:
            gate.mask.zero_()
            return torch.zeros_like(observed)
    elif torch.linalg.matrix_rank(A)<5:
        raise ValueError('Rank deficient RDC design')
    return design@(torch.linalg.pinv(A)@y)


def distance(w,r,power=-6):
    return average(w,r.pow(power)).pow(1/power)


def karplus(w,dihedral,A,B,C,offset,gate=None):
    c = torch.cos(dihedral+offset)
    values = A*c.square()+B*c+C
    if gate is not None:
        gate.observe(values)
    return reduce_frames(w,values,gate)


def hdx(w,open_state,intrinsic_rate,seconds=30):
    return -torch.expm1(-seconds*intrinsic_rate*average(w,open_state))


def melting(w,folded):
    return average(w,folded.to(w))


def cryo_em(w,projections,ctf):
    return torch.fft.ifft2(torch.fft.fft2(average(w,projections))*ctf).real


def fret(w,distances,r0):
    return average(w,1/(1+(distances/r0)**6))


def r_factor(w,amplitudes,measured):
    return (average(w,amplitudes).abs()-measured).abs().sum()/measured.abs().sum()


def ensemble_readouts(x,w,p,spec,context=None,*,tensors=False,gate=None):
    """Coordinate observables for an aligned PDB ensemble. Atom indices are zero-based."""
    require(gate is None or len(spec)==1,'Use one variance gate per readout')
    result = {}
    for item in spec:
        key = item['name']
        kind = item['type']
        ids = item.get('atoms',[])
        probes = [ids,item.get('label',{}).get('frame',[]),item.get('acceptors',[]),item.get('hbond',[]),*item.get('pairs',[]),
                  *item.get('dihedrals',[]),*(r['atoms'] for r in item.get('rings',[])),
                  *(site['frame'] for site in item.get('labels',[]))]
        require(key not in result and all(isinstance(i,int) and 0<=i<len(p.atoms)
                                         for probe in probes for i in probe),'Readout keys or atoms')
        if kind=='Rg':
            y = x[:,p.ca]
            value = average(w,(y-y.mean(1,keepdim=True)).square().sum(-1).mean(-1).sqrt())
        elif kind in ('NOE','FRET','distance'):
            i,j = ids
            vector = x[:,j]-x[:,i]
            r = vector.norm(dim=-1)
            require(torch.all(r>0),'Zero probe separation')
            if kind=='NOE':
                inv6 = r.clamp_min(1.5).pow(-6)
                if gate is not None:
                    gate.observe(inv6)
                value = reduce_frames(w,inv6,gate).pow(-1/6)
            elif kind=='FRET':
                value = fret(w,r,item['R0'])
            else:
                value = average(w,r)
        elif kind=='JCOUP':
            i,j,k,l = ids
            normalize = torch.nn.functional.normalize
            u = normalize(x[:,k]-x[:,j],dim=1)
            v = torch.linalg.cross(u,x[:,i]-x[:,j])
            t = torch.linalg.cross(u,x[:,l]-x[:,k])
            phi = torch.atan2((torch.linalg.cross(v,t)*u).sum(1),(v*t).sum(1))
            value = karplus(w,phi,*item.get('coefficients',(6.98,-1.38,1.72,-torch.pi/3)),gate=gate)
        elif kind=='SAXS':
            q = x.new_tensor(item['q'])
            form = x.new_tensor(item['form'])
            require(form.shape==(len(q),x.size(1)),'SAXS form factors')
            if 'excluded_form' in item:
                excluded = x.new_tensor(item['excluded_form'])
                require(excluded.shape==form.shape,'Excluded-solvent form factors')
                scale = item.get('radius_scale',1.)
                form = form-excluded*scale**3
            if 'shell_form' in item:
                shell = x.new_tensor(item['shell_form'])
                require(shell.shape==form.shape,'Unit-contrast shell form factors')
                form = form+item.get('contrast',0.)*shell
            scattering = torch.cat([debye(a,q,form) for a in x.split(1)])
            if gate is not None:
                gate.observe(scattering)
            value = reduce_frames(w,scattering,gate)
            if 'buffer' in item:
                buffer = x.new_tensor(item['buffer'])
                require(buffer.shape==q.shape,'One buffer intensity per q')
                value = value-item.get('buffer_fraction',0.)*buffer
        elif kind=='per_frame':
            h = x.new_tensor(item['values'])
            require(len(h)==len(w),'One computed value per frame')
            value = average(w,h)
        else:
            from .operators import evaluate
            value = evaluate(x,w,p,item,context,gate)
        require(torch.isfinite(value).all(),'Non-finite readout')
        result[key] = value if tensors else {'type':kind,'value':value.tolist()}
    return result
