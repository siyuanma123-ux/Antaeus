"""Relative-entropy projection on fixed frame pools, Methods Eq. (10)."""
import numpy as np
from scipy.special import logsumexp, softmax
from .cohorts import require


def refresh(delta_energy,beta):
    weights = softmax(-beta*np.asarray(delta_energy))
    fraction = 1/(len(weights)*np.dot(weights,weights))
    return weights,fraction,fraction<.30


def mbar(reduced,counts,tolerance=1e-9):
    """Reduced potentials [sampled states, pooled frames]. Return log mixture denominators."""
    require(len(counts)==len(reduced)<=4 and sum(counts)==reduced.shape[1]
            and min(counts)>0,'MBAR frame counts')
    f = np.zeros(len(counts))
    for _ in range(10000):
        logden = logsumexp((np.log(counts)+f)[:,None]-reduced,axis=0)
        new = -logsumexp(-reduced-logden,axis=1)
        new -= new[0]
        if abs(new-f).max()<tolerance:
            return logden
        f = new
    raise RuntimeError('MBAR convergence')


def penalty(phi,cmap_strength,chi_strength,pair_strength):
    """Value and gradient on periodic grids, cosine/sine pairs and C12/C6 changes."""
    grid = phi[:11520].reshape(20,24,24)
    chi = phi[11520:11952].reshape(18,2,6,2)
    pairs = phi[11952:].reshape(40,2)
    def second(x,axis):
        return np.roll(x,1,axis)+np.roll(x,-1,axis)-2*x
    grid_grad = cmap_strength*sum(second(second(grid,d),d) for d in (1,2))
    chi_grad = chi_strength*chi*np.arange(1,7)[None,None,:,None]**2
    g = np.concatenate((grid_grad.ravel(),chi_grad.ravel(),pair_strength*pairs.ravel()))
    return .5*phi@g,g


def distill_step(phi,systems,radius,regularizer):
    """One trust-region step. Each system has features, target mean, log base measure and β.
    regularizer is the symmetric quadratic penalty Hessian.
    """
    def evaluate(x,hessian):
        value = .5*x@(regularizer@x)
        gradient = regularizer@x
        H = regularizer.copy() if hessian else None
        ess = np.inf
        for features,target,logbase,beta in systems:
            logits = logbase-beta*(features@x)
            w = softmax(logits)
            ess = min(ess,1/(w@w))
            mean = w@features
            value += x@target+logsumexp(logits)/beta
            gradient += target-mean
            if hessian:
                centered = features-mean
                H += beta*(centered.T*w)@centered
        return value,gradient,H,ess
    old,g,H,_ = evaluate(phi,True)
    step = np.linalg.solve(H,-g)
    step *= min(1.,radius/max(np.linalg.norm(step),1e-15))
    value,_,_,ess = evaluate(phi+step,False)
    if ess<50 or value>old:
        return phi,radius/2,False
    return phi+step,radius,True


def distill(phi,simulate,regularizer,radius):
    """simulate receives the current coefficients and returns pooled MBAR systems."""
    for iteration in range(12):
        systems = list(simulate(phi,iteration))
        require(len(systems)>0,'Empty simulation pool')
        phi,radius,_ = distill_step(phi,systems,radius,regularizer)
    return phi


def pooled_base(features,parameters,counts,beta):
    """U0 cancels from all reduced potential differences at a fixed condition."""
    reduced = beta*(np.stack(parameters)@features.T)
    return -mbar(reduced,np.asarray(counts,dtype=int))


def smooth_hessian(strength):
    """Sparse periodic second differences, harmonic order weights and pair ridge."""
    from scipy.sparse import block_diag,diags,eye,kron
    require(len(strength)==3 and min(strength)>0,'Positive smoothing strengths')
    d = diags([1.,1.,-2.,1.,1.],[-23,-1,0,1,23],shape=(24,24),format='csr')
    grid = kron(d.T@d,eye(24))+kron(eye(24),d.T@d)
    chi = np.tile(np.repeat(np.arange(1.,7.)**2,2),36)
    return block_diag([strength[0]*kron(eye(20),grid),strength[1]*diags(chi),
                       strength[2]*eye(80)],format='csr')


def newton(phi,systems,damping,smooth,distributed=False):
    """Damped moment matching. Reopen disk-backed pools one system at a time."""
    from scipy.linalg import solve
    from .parallel import reduce_array
    def evaluate(x,build):
        g = np.zeros_like(x)
        value = 0.
        H = np.zeros((len(x),len(x))) if build else None
        ess = np.inf
        for A,target,base,beta in systems:
            logits = base-beta*(A@x)
            w = softmax(logits)
            ess = min(ess,1/(w@w))
            value += x@target+logsumexp(logits)/beta
            if build:
                mean = w@A
                g += target-mean
                for i in range(0,len(A),2048):
                    h = A[i:i+2048]-mean
                    # Accumulate exact covariance blocks without constructing a frame-square matrix.
                    for j in range(0,len(x),512):
                        H[j:j+512] += beta*(h[:,j:j+512].T*w[i:i+len(h)])@h
        if distributed:
            value = reduce_array(np.array([value]))[0]
            ess = reduce_array(np.array([ess]),minimum=True)[0]
            if build:
                reduce_array(g)
                reduce_array(H)
        if build:
            coo = smooth.tocoo()
            np.add.at(H,(coo.row,coo.col),coo.data)
        reg = smooth@x
        return value+.5*x@reg,g+reg,H,ess
    old,g,H,_ = evaluate(phi,True)
    H.flat[::len(phi)+1] += damping
    step = solve(H,-g,assume_a='pos',check_finite=True)
    del H
    value,_,_,ess = evaluate(phi+step,False)
    ok = bool(np.isfinite(value) and ess>=50 and value<=old)
    return (phi+step if ok else phi),max(1e-12,damping/2 if ok else damping*3),ok,float(ess)
