"""Coordinate, instrument and basin operators. All atom and anchor indices are zero based."""
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from .cohorts import require
from .landscape import R
from .observables import reduce_frames,average,rdc,cryo_em,order_parameter


def aligned(x,ca,reference=None):
    require(len(ca)>=3,'At least three alignment atoms')
    a = x[:,ca]
    center = a.mean(1,keepdim=True)
    y = a-center
    target = y[0] if reference is None else reference[ca]-reference[ca].mean(0)
    u,_,v = torch.linalg.svd(y.transpose(1,2)@target)
    sign = torch.linalg.det(u@v).sign()
    u = torch.cat([u[:,:,:2],u[:,:,2:]*sign[:,None,None]],2)
    return (x-center)@(u@v)


def torsion(x,ids):
    a,b,c,d = x[:,ids].unbind(1)
    axis = F.normalize(c-b,dim=-1)
    v = torch.linalg.cross(axis,a-b)
    t = torch.linalg.cross(axis,d-c)
    return torch.atan2((torch.linalg.cross(v,t)*axis).sum(1),(v*t).sum(1))


def shifts(x,item):
    features = []
    for ids in item['dihedrals']:
        angle = torsion(x,ids)
        features.extend([angle.cos(),angle.sin()])
    n,h,o = x[:,item['hbond']].unbind(1)
    cosine = (F.normalize(n-h,dim=-1)*F.normalize(o-h,dim=-1)).sum(1)
    features.extend([(h-o).norm(dim=-1),torch.acos(cosine.clamp(-1.,1.))])
    local = x.new_tensor(item['neighbors']).expand(len(x),-1)
    values = torch.cat([torch.stack(features,1),local],1)
    with torch.random.fork_rng(devices=[]):
        proxy = torch.nn.Sequential(torch.nn.Linear(values.size(1),128),torch.nn.SiLU(),
                                    torch.nn.Linear(128,128),torch.nn.SiLU(),torch.nn.Linear(128,1))
    proxy.load_state_dict(torch.load(Path(item['proxy']),weights_only=True,map_location='cpu'))
    result = item.get('scale',1.)*proxy.to(x).eval().requires_grad_(False)(values).flatten()+item.get('offset',0.)
    i,j = item['atoms']
    probe = x[:,i]
    for ring in item.get('rings',[]):
        points = x[:,ring['atoms']]
        a = points-probe[:,None]
        b = a.roll(-1,1)
        normal = F.normalize(torch.linalg.cross(a,b,dim=-1).sum(1),dim=-1)
        area = (torch.linalg.cross(a,b,dim=-1)*normal[:,None]).sum(-1)/2
        r3 = a.norm(dim=-1).clamp_min(.1).pow(-3)
        result = result+ring['coefficient']*(area*(r3+r3.roll(-1,1))).sum(1)
    if 'charges' in item:
        delta = probe[:,None]-x
        E = (delta*x.new_tensor(item['charges'])[None,:,None]/delta.norm(dim=-1,keepdim=True).clamp_min(.1)**3).sum(1)
        result = result+item['epsilon']*(E*F.normalize(probe-x[:,j],dim=1)).sum(1)
    return result


def basin(item,context):
    G,fields,c = context['G'],context['fields'],context['condition']
    mask = torch.as_tensor(item['folded'],device=G.device,dtype=torch.bool)
    require(mask.shape==G.shape and mask.any() and (~mask).any(),'Both basins required')
    def logweights(energy,T):
        return -energy/(R*T)
    def difference(energy,T):
        u = logweights(energy,T)
        return R*T*(u[~mask].logsumexp(0)-u[mask].logsumexp(0))
    if item['type']=='PRESS':
        u = logweights(G,c.T)
        def mean(indices):
            return u[indices].softmax(0)@fields.volume[indices]
        return mean(mask)-mean(~mask)
    if 'baseline' in item:
        intercept = G.new_tensor(item['baseline'])
        slopes = G.new_tensor(item.get('slopes',[0.,0.]))+item.get('slope_correction',0.)
        signal = intercept+slopes*(c.T-item['baseline_T'])
        folded = torch.softmax(logweights(G,c.T),0)[mask].sum()
        return signal[0]*folded+signal[1]*(1-folded)
    if 'bracket' not in item:
        return difference(G,c.T)
    def at(temp):
        return difference(context['energy_at'](temp),temp)
    lo,hi = item['bracket']
    left = at(lo)
    require(0<lo<hi and left*at(hi)<=0,'Unbracketed melting temperature')
    for _ in range(35):
        mid = (lo+hi)/2
        if at(mid)*left>0:
            lo = mid
        else:
            hi = mid
    root = (lo+hi)/2
    # Implicit derivative at the converged zero. Detach the local temperature slope.
    step = max(root*1e-4,.01)
    slope = ((at(root+step)-at(root-step))/(2*step)).detach()
    require(slope.abs()>1e-8,'Degenerate melting transition')
    residual = at(root)
    return G.new_tensor(root)-(residual-residual.detach())/slope


def em(x,w,item,gate=None):
    ctf = x.new_tensor(item['ctf'])
    size = ctf.size(0)
    require(ctf.shape==(size,size) and item['pixel']>0 and item['sigma']>0,'EM grid')
    grid = (torch.arange(size,device=x.device)-(size-1)/2)*item['pixel']
    q = torch.fft.fftfreq(size,d=item['pixel'],device=x.device)
    q2 = q[:,None]**2+q**2
    if 'defocus_delta' in item:
        quadrature = x.new_tensor(item['ctf_quadrature'])
        require(quadrature.shape==ctf.shape,'CTF phase components must share a grid')
        phase = math.pi*item['wavelength_A']*q2*item['defocus_delta']
        ctf = ctf*phase.cos()+quadrature*phase.sin()
    filt = ctf*torch.exp(-item.get('B',0.)*q2/4)
    images = []
    for rot in x.new_tensor(item['rotations']):
        projection = x.new_zeros(size,size)
        raw = []
        for chunk,weights in zip(x.split(8),w.split(8)):
            xy = (chunk@rot.T)[:,:,:2]
            density = torch.exp(-.5*((xy[...,None]-grid)/item['sigma'])**2)
            views = density[:,:,1].transpose(1,2)@density[:,:,0]
            if gate is None:
                projection += average(weights,views)
            else:
                raw.append(views)
        if gate is not None:
            views = torch.cat(raw)
            if gate.cursor is None:
                with torch.no_grad():
                    gate.observe(torch.fft.ifft2(torch.fft.fft2(views)*filt.detach()).real)
            projection = gate.reduce(w,views)
        images.append(cryo_em(w.new_ones(1),projection[None],filt))
    images = torch.stack(images)
    if len(images)==1:
        return images[0]
    require(item['noise']>0,'Pixel noise')
    residual = (images-x.new_tensor(item['image']))/(item['noise']*item.get('noise_scale',1.))
    if gate is not None:
        residual = residual.masked_fill(~gate.mask,0.)
    scores = -.5*residual.square().sum((1,2))
    return average(scores.softmax(0),images)


def crystal(x,w,item):
    # Direct Fourier sum for the supplied reflections, with work-only scale and B fit.
    h = x.new_tensor(item['hkl'])
    reciprocal = h@torch.linalg.inv(x.new_tensor(item['cell'])).T
    measured = x.new_tensor(item['observed'])
    test = torch.tensor(item['free'],device=x.device,dtype=torch.bool)
    require(test.shape==measured.shape==(len(h),) and test.any() and (~test).sum()>=2,'Free/work reflections')
    f = x.new_tensor(item['form'])
    require(f.shape==(len(h),x.size(1)),'Crystallographic scattering factors')
    total = 0
    for chunk,weights in zip(x.split(8),w.split(8)):
        phase = 2*math.pi*((chunk+x.new_tensor(item.get('origin',[0,0,0])))@reciprocal.T)
        total = total+(torch.polar(torch.ones_like(phase),phase)*f.T*weights[:,None,None]).sum((0,1))
    amplitude = total.abs()
    a = torch.stack([torch.ones_like(measured),-reciprocal.square().sum(1)/4],1)
    keep = ~test & (measured>0) & (amplitude>0)
    require(keep.sum()>=2 and measured[test].sum()>0 and torch.linalg.matrix_rank(a[keep])==2,'Work set scale fit')
    beta = torch.linalg.pinv(a[keep])@torch.log(measured[keep]/amplitude[keep])
    return (amplitude[test]*(a[test]@beta).exp()-measured[test]).abs().sum()/measured[test].sum()


def probe_cloud(x,site,width=1.):
    # Place a user-supplied rotamer or accessible-volume cloud in a local frame.
    a,b,c = x[:,site['frame']].unbind(1)
    u = F.normalize(b-a,dim=-1)
    v = F.normalize(torch.linalg.cross(u,c-a),dim=-1)
    basis = torch.stack([u,torch.linalg.cross(v,u),v],1)
    offsets = x.new_tensor(site['offsets'])
    prior = x.new_tensor(site.get('weights',[1.]*len(offsets)))
    require(prior.shape==(len(offsets),) and (prior>=0).all() and prior.sum()>0,'Label probabilities')
    center = (prior/prior.sum())@offsets
    xyz = a[:,None]+(center+width*(offsets-center))@basis
    r = torch.cdist(xyz,x).clamp_min(.5)
    lj = (site['radius']/r)**6
    energy = site['epsilon_kT']*(lj.square()-2*lj).sum(-1)
    return xyz,(prior.log()-energy).softmax(1)


def labels(x,w,item):
    grid = x.new_tensor(item['grid'])
    require(grid.ndim==1 and len(grid)>1 and (grid.diff()>0).all(),'Ordered label grid')
    deer = item['type']=='DEER'
    distribution = torch.zeros_like(grid)
    for chunk,weights in zip(x.split(4),w.split(4)):
        (a,u),(b,v) = [probe_cloud(chunk,site) for site in item['labels']]
        r = torch.cdist(a,b).clamp_min(.01)
        probability = u[:,:,None]*v[:,None,:]
        if deer:
            require(item['width']>0,'DEER width')
            for y,p in zip(r.split(16,dim=1),probability.split(16,dim=1)):
                kernel = (-.5*((y[...,None]-grid)/item['width'])**2).softmax(-1)
                distribution += (weights[:,None,None,None]*p[...,None]*kernel).sum((0,1,2))
        else:
            require(item['R0']>0 and item['photons']>0 and (grid>0).all() and (grid<1).all(),'FRET grid')
            eff = (probability/(1+(r/item['R0'])**6)).sum((1,2)).clamp(1e-6,1-1e-6)
            kernel = (item['photons']*eff[:,None]-1)*grid.log()+(item['photons']*(1-eff[:,None])-1)*torch.log1p(-grid)
            distribution += weights@kernel.softmax(1)
    if deer and 'times' in item:
        require((grid>0).all(),'Positive spin distances')
        xi = (torch.arange(256,device=x.device)+.5)/256
        phase = x.new_tensor(item['times'])[:,None]*item['dipolar_constant']/grid**3
        return (phase[...,None]*(3*xi**2-1)).cos().mean(-1)@distribution
    return distribution


def evaluate(x,w,p,item,context,gate=None):
    kind = item['type']
    if kind in ('CS-NMR','CS-SC'):
        shift = shifts(x,item)
        if gate is not None:
            gate.observe(shift)
        return reduce_frames(w,shift,gate)
    if kind in ('PRESS','stability'):
        return basin(item,context)
    if kind=='EM-HET':
        return em(x,w,item,gate)
    if kind=='XTAL':
        return crystal(x,w,item)
    if kind in ('DEER','smFRET'):
        return labels(x,w,item)
    if kind=='HDX':
        i = item['atoms'][0]
        neighbors = (p.residue-p.residue[i]).abs()>2
        contact = (x[:,i,None]-x[:,neighbors]).norm(dim=-1)
        hb = (x[:,i,None]-x[:,item['acceptors']]).norm(dim=-1)
        protection = (item.get('beta_c',.35)*((6.5-contact)/.5).sigmoid().sum(1)+
                      item.get('beta_h',2.)*((2.4-hb)/.2).sigmoid().sum(1))
        if gate is not None:
            gate.observe(protection)
        logp = reduce_frames(w,protection,gate)
        if 'seconds' in item:
            return -torch.expm1(-item['seconds']*item['intrinsic_rate']*torch.sigmoid(-logp))
        return logp
    if kind=='PRE':
        i,j = item['atoms']
        tau = item['tau']
        if 'label' in item:
            xyz,prob = probe_cloud(x,item['label'],item.get('width_scale',1.))
            r = (x[:,i,None]-xyz).norm(dim=-1).clamp_min(1.5)
            inv6 = (prob*r.pow(-6)).sum(1)
        else:
            inv6 = (x[:,i]-x[:,j]).norm(dim=-1).clamp_min(1.5).pow(-6)
        rate = item['K']*inv6*(4*tau+3*tau/(1+(item['omega']*tau)**2))
        if gate is not None:
            gate.observe(rate)
        return reduce_frames(w,rate,gate)
    if kind=='RDC':
        frames = aligned(x,p.ca,gate.reference if gate is not None else None)
        i,j = torch.tensor(item['pairs'],device=x.device).T
        observed = x.new_tensor(item['observed']) if 'observed' in item else None
        return rdc(w,frames[:,i]-frames[:,j],observed,item.get('tensor'),gate)
    if kind=='S2':
        i,j = item['atoms']
        frames = aligned(x,p.ca,gate.reference if gate is not None else None)
        return order_parameter(w,frames[:,j]-frames[:,i],gate)
    raise ValueError(f'Unknown readout {kind}')
