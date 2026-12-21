"""Training-only lag statistics, Sobol directions and finite-volume kinetics."""
import numpy as np
import torch
from .cohorts import require
from .landscape import R,sobol_anchors


def water(T):
    """Vogel water viscosity in Pa s. Only the ratio enters the mobility."""
    require(T>140.,'Supply viscosities below the Vogel temperature')
    return 2.414e-5*10**(247.8/(T-140.))


def modes(x,y):
    """Left singular functions of the whitened lag operator, ordered by singular value."""
    x,y = x.double(),y.double()
    require(x.shape==y.shape and x.ndim==2 and len(x)>1,'Lagged latent pairs')
    center = x.mean(0)
    a,b = x-center,y-y.mean(0)
    n = len(x)-1
    eye = torch.eye(x.size(1),device=x.device,dtype=x.dtype)
    def root(cov):
        v,q = torch.linalg.eigh(cov)
        return (q*v.clamp_min(1e-6*v.mean().clamp_min(1.)).rsqrt())@q.T
    cov = a.T@a/n
    left = root(cov)
    u,s,_ = torch.linalg.svd(left@(a.T@b/n)@root(b.T@b/n))
    basis = left@u
    basis = basis/basis.norm(dim=0)
    signs = basis.gather(0,basis.abs().argmax(0,keepdim=True)).sign()
    return dict(basis=(basis*signs).cpu(),mean=center.cpu(),covariance=(cov+1e-6*eye).cpu(),
                singular_values=s.cpu(),pairs=len(x))


@torch.no_grad()
def calibrate(model,rows,device,reference,initialize=False):
    """Fit lag coordinates on the frozen encoder or regress a short-time diffusion prior."""
    from .engine import dataset
    first,last = [],[]
    lhs = rhs = None
    for row in rows:
        require(row['split']=='train' and row['source']=='mdCATH','Training trajectories only')
        p,data = dataset(row['path'],device)
        lag = int(row['lag_frames'])
        ix = torch.linspace(0,len(p.xyz)-lag-1,min(64,len(p.xyz)-lag),device=device).long()
        require(len(ix)>0,'No lagged pairs')
        z = torch.cat([p.latent(model,None,p.xyz[j]) for j in
                       torch.cat([ix,ix+(1 if initialize else lag)]).split(16)])
        a,b = z.chunk(2)
        if not initialize:
            first.append(a.cpu())
            last.append(b.cpu())
            continue
        T,T0 = row['T'],reference['T0']
        ratio = (T/T0)*(row.get('eta0') or water(T0))/(row.get('eta') or water(T))
        delta = (b-a).double()
        D = delta.T@delta/(2*len(ix)*float(data['frame_ns'])*ratio)
        eye = torch.eye(len(D),device=device,dtype=D.dtype)
        L = torch.linalg.cholesky(.95*D+(.05*D.diag().mean()+1e-5)*eye)
        i,j = torch.tril_indices(len(D),len(D),device=device)
        v = L[i,j]
        positive = (v-.001).clamp_min(1e-5)
        target = torch.where(i==j,positive+torch.log(-torch.expm1(-positive)),v/.05)
        s = p.representations(model).mean(0).expand(len(a),1,-1)
        X = model.diffusion.features(a,s).double()
        if lhs is None:
            lhs = torch.eye(X.size(1),device=device,dtype=X.dtype)*.01
            rhs = X.new_zeros(X.size(1),len(target))
        lhs += X.T@X
        rhs += X.T@target.expand(len(X),-1)
    if initialize:
        require(lhs is not None,'Missing diffusion initialization data')
        model.diffusion.out.weight.copy_(torch.linalg.solve(lhs,rhs).T)
    else:
        return modes(torch.cat(first),torch.cat(last))


def anchors(settings,state,like,n,center=None):
    width = state['config']['z']
    lag = state.get('lag_statistics') or {}
    require(lag or state.get('version',0)<5 or 'basis' in settings,'Missing fitted slow modes')
    def get(key,default):
        return torch.as_tensor(settings.get(key,lag.get(key,default)),device=like.device,dtype=torch.double)
    Q = get('basis',torch.eye(width))
    require(Q.shape==(width,width) and torch.linalg.matrix_rank(Q)==width,'Slow basis must span z')
    mean = get('mean',torch.zeros(width))
    cov = get('covariance',torch.eye(width))
    require(mean.shape==(width,) and cov.shape==(width,width) and torch.allclose(cov,cov.T),
            'Anchor prior dimensions')
    if center is not None and 'mean' not in settings:
        mean = center.double()
    cov = Q.T@cov@Q
    require(torch.linalg.cholesky_ex(cov).info.item()==0,'Positive anchor covariance')
    mix = torch.linalg.solve(cov[:3,:3],cov[:3,3:])
    bounds = get('bounds',[[-2.]*3,[2.]*3])
    require(bounds.shape==(2,3) and (bounds[0]<bounds[1]).all(),'Sobol bounds')
    if 'bounds' not in settings:
        bounds = mean@Q[:,:3]+bounds*cov.diag()[:3].sqrt()
    elif center is not None and 'mean' not in settings:
        bounds = bounds+mean@Q[:,:3]
    projected = mean@Q
    slow = sobol_anchors(*bounds,lambda t:projected[3:]+(t-projected[:3])@mix,n=n)
    return torch.linalg.solve(Q.T,slow.T).T.to(like)


def mesh(z):
    """Bounded Voronoi cells in the affine span of the conditional-mean anchors."""
    from scipy.spatial import ConvexHull,HalfspaceIntersection
    z = np.asarray(z,float)
    _,s,v = np.linalg.svd(z-z.mean(0),full_matrices=False)
    rank = int((s>s[0]*1e-5).sum())
    require(len(z)>=2 and 1<=rank<=3,'Provide a kinetic mesh for nonplanar high-dimensional supports')
    points = (z-z.mean(0))@v[:rank].T
    require(len(np.unique(points,axis=0))==len(z),'Repeated kinetic anchors')
    if rank==1:
        x = points[:,0]
        ids = np.argsort(x)
        gaps = np.diff(x[ids])
        vol = np.empty(len(z))
        vol[ids] = .5*(np.r_[gaps[0],gaps]+np.r_[gaps,gaps[-1]])
        return np.stack([ids[:-1],ids[1:]],1),np.ones(len(gaps)),vol
    extent = np.ptp(points,axis=0)
    pad = extent/(2*len(points)**(1/rank))
    lo,hi = points.min(0)-pad,points.max(0)+pad
    box = np.c_[np.vstack([np.eye(rank),-np.eye(rank)]),np.r_[-hi,lo]]
    faces,area,volume = [],[],[]
    for i,x in enumerate(points):
        delta = points-x
        ids = np.arange(len(points))!=i
        indices = np.flatnonzero(ids)
        normals = delta[ids]
        cuts = np.c_[normals,-(normals*(points[ids]+x)).sum(1)/2]
        cell = HalfspaceIntersection(np.vstack([cuts,box]),x)
        vertices = cell.intersections
        volume.append(ConvexHull(vertices).volume)
        for k in sorted({idx for facet in cell.dual_facets for idx in facet}):
            if k>=len(indices) or indices[k]<=i:
                continue
            shared = vertices[[k in f for f in cell.dual_facets]]
            if len(shared)<rank:
                continue
            _,sing,basis = np.linalg.svd(shared-shared.mean(0),full_matrices=False)
            if sing[rank-2]<1e-10:
                continue
            face = shared@basis[:rank-1].T
            area.append(np.ptp(face) if rank==2 else ConvexHull(face).volume)
            faces.append((i,int(indices[k])))
    require(np.isclose(sum(volume),np.prod(hi-lo),rtol=1e-6),'Voronoi volume mismatch')
    return np.asarray(faces),np.asarray(area),np.asarray(volume)


def kinetics(model,z,s,reference,options,labels):
    from .inference import committor
    spec = options.get('kinetics')
    if spec is False or (spec is None and not {'A','B'}<=set(labels)):
        return None
    spec = {} if spec is True or spec is None else spec
    a,b = spec.get('from','A'),spec.get('to','B')
    A,B = [np.array([v==k for v in labels]) for k in (a,b)]
    require(len(labels)==len(z) and a!=b and A.any() and B.any(),'Define kinetic boundary states')
    coords = z.double().cpu().numpy()
    if 'faces' in spec:
        faces,area,volume = [np.asarray(spec[k]) for k in ('faces','area','volume')]
    else:
        faces,area,volume = mesh(coords)
    require(faces.ndim==2 and faces.shape[1]==2 and np.issubdtype(faces.dtype,np.integer)
            and faces.min()>=0 and faces.max()<len(z) and area.shape==(len(faces),)
            and volume.shape==(len(z),),'Kinetic mesh dimensions')
    T0 = reference['T0']
    base = model.diffusion(z,T0,T0,1.,1.,pooled=s.mean(0)).double().cpu().numpy()
    def solve(G,T):
        eta = spec.get('eta',water(T))
        eta0 = spec.get('eta0',water(T0))
        require(eta0>0 and eta>0,'Positive viscosity')
        D = base*(T/T0)*(eta0/eta)
        q,k,t = committor(coords,D,G.double().cpu().numpy(),1/(R*T),faces,area,volume,A,B)
        require(np.isfinite(k) and k>0 and np.isfinite(t).all() and (t>0).all(),'Invalid kinetic solution')
        return dict(committor=q.tolist(),rate_per_ns=float(k),timescales_ns=t.tolist())
    return solve
