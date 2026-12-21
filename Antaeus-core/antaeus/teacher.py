"""Teacher projection and refreshed supports for one round of student training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import torch.distributed as dist
from scipy.special import softmax
from .cohorts import require
from .distillation import newton,smooth_hessian,pooled_base,refresh
from .forcefield import WIDTH,simulate,export,load_spec
from .landscape import R


def md_spec(row,root,digest):
    path = (root/row['md_config']).resolve()
    require(digest(path)==row['md_sha256'],'Simulation mapping fingerprint')
    spec = load_spec(path)
    for key in ('positions','system_xml'):
        require(digest(Path(spec[key]))==spec[key+'_sha256'],'Simulation input fingerprint')
    return spec


class Pools:
    def __init__(self,folder,systems):
        self.folder,self.systems = Path(folder),systems
        self.entries = [[] for _ in systems]
        self.bases = {}

    def add(self,i,iteration,features,phi):
        path = self.folder/f'{i}-{iteration}.npy'
        np.save(path,features,allow_pickle=False)
        queue = self.entries[i]
        queue.append((path,phi.copy(),len(features)))
        if len(queue)>4:
            queue.pop(0)[0].unlink()
        self.bases.pop(i,None)

    def __iter__(self):
        for i,(_,target,_,beta,_) in enumerate(self.systems):
            files,params,counts = zip(*self.entries[i])
            A = np.concatenate([np.load(f,mmap_mode='r',allow_pickle=False) for f in files])
            if i not in self.bases:
                self.bases[i] = pooled_base(A,params,counts,beta)
            yield A,target,self.bases[i],beta


@torch.no_grad()
def update(model,rows,device,reference,initial,folder,seed,small,previous=None):
    from .engine import dataset,energy,condition_of
    from scipy.sparse import eye
    systems,seen = [],set()
    rank,size = (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)
    folder = Path(folder)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    for row in sorted(rows,key=lambda r:(str(r['id']),r['condition'])):
        key = (row['id'],row['condition'])
        if key in seen:
            continue
        seen.add(key)
        index = len(seen)-1
        if index%size!=rank:
            continue
        row = dict(row,_index=index)
        p,d = dataset(row['path'],device)
        prior_support = (previous or {}).get(key)
        if prior_support is not None:
            x = prior_support['xyz'].to(p.xyz)
            p.xyz = x-x.mean(1,keepdim=True)
        s = p.representations(model)
        z = p.latent(model,s,p.xyz)
        c = condition_of(row)
        f,_ = energy(model,p,s,z,p.xyz,row.get('sites',[]),c,reference)
        beta = 1/(R*c.T)
        A = d['features'].cpu().numpy()
        prior = d['prior_logits'].cpu().double().numpy()
        require(A.ndim==2 and len(A)==len(f)>=50 and prior.shape==(len(f),),'Frame support for teacher')
        weights = softmax(-beta*f.cpu().double().numpy())
        target_features = A if prior_support is None else prior_support['features'].cpu().numpy()
        systems.append((A,weights@target_features,prior,beta,row))
    if small:
        with np.load(rows[0]['path'],allow_pickle=False) as data:
            n = data['features'].shape[1]
    else:
        n = WIDTH
    require(all(x[0].shape[1]==n for x in systems),'Shared force-field features')
    phi = np.zeros(n) if initial is None else initial.cpu().double().numpy().copy()
    ridge = rows[0].get('ridge',.05)
    require(ridge>0 and all(r.get('ridge',.05)==ridge for r in rows),'Shared force-field regularization')
    smooth = ridge*eye(n) if small else smooth_hessian((ridge,ridge,ridge))
    damping = .001
    rng = np.random.default_rng(seed)
    diagnostics = []
    with TemporaryDirectory(dir=folder) as scratch:
        pools = Pools(scratch,systems)
        for iteration in range(12):
            if small:
                data = [(A,target,prior,beta) for A,target,prior,beta,_ in systems]
            else:
                for i,(_,_,_,_,row) in enumerate(systems):
                    local_seed = np.random.SeedSequence([seed,iteration,row['_index']]).generate_state(1)[0]
                    values,_ = simulate(phi,row['_md'],row['T'],row['P'],local_seed)
                    pools.add(i,iteration,values,phi)
                data = pools
            phi,damping,ok,ess = newton(phi,data,damping,smooth,distributed=size>1)
            diagnostics.append(dict(iteration=iteration+1,accepted=ok,min_ess=ess,damping=damping))
    accepted = sum(t['accepted'] for t in diagnostics)
    require(accepted>0,'Teacher update rejected')
    refreshed = {}
    controls = set() if small else set(rng.choice(len(seen),min(100,len(seen)),replace=False))
    snapshots = []
    for A,_,prior,beta,row in systems:
        i = row['_index']
        spec = row.get('_md')
        if not small:
            export(phi,folder/str(i),spec)
        w,fraction,collapsed = refresh(A@phi,beta)
        record = dict(index=i,id=row['id'],condition=row['condition'],kish=float(fraction),
                      resampled=bool(collapsed),control=i in controls)
        if collapsed or i in controls:
            require(spec is not None,'A direct simulation is required for a collapsed support')
            local_seed = np.random.SeedSequence([seed,12,i]).generate_state(1)[0]
            values,xyz = simulate(phi,spec,row['T'],row['P'],local_seed,keep=64)
            frame_ids = np.linspace(0,len(values)-1,64,dtype=int)
            record['feature_rms'] = float(np.mean((w@A-values.mean(0))**2)**.5)
            if collapsed:
                refreshed[row['id'],row['condition']] = dict(xyz=torch.from_numpy(xyz),
                        features=torch.from_numpy(values[frame_ids]))
        snapshots.append(record)
    if size>1:
        gathered = [None]*size
        dist.all_gather_object(gathered,(snapshots,refreshed))
        snapshots = sorted((r for group,_ in gathered for r in group),key=lambda r:r['index'])
        refreshed = {k:v for _,changes in gathered for k,v in changes.items()}
    if rank==0:
        with (folder/'teacher.json').open('w') as f:
            json.dump(dict(iterations=diagnostics,systems=snapshots),f,allow_nan=False)
    return torch.from_numpy(phi),accepted,refreshed
