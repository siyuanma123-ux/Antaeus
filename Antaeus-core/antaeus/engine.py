"""Training and local state management for single-chain systems."""
from pathlib import Path
from collections import defaultdict
import json
import os
import random
import numpy as np
import torch
from .instruments import Instruments, noise_floor, profile_curve
from .adjoint import freeze_reference, Support, alignment_loss
from .observables import VarianceGate
from .discriminator import AlignmentDiscriminator
from .cohorts import require, PARENTS, validate_partitions
from .integrity import digest
from .network import Antaeus
from .protein import Protein
from .landscape import Conditions, R, free_energy
from .training import (Trainer, STEPS, MODALITIES, FAMILY_RATIOS, observation,
                       flow_loss, vamp2, objective, learning_rate, check_batch)
from .grouping import check_support,check_pair,ordered,channel
from .teacher import update as teacher_update,md_spec
from .kinetics import calibrate
from .forcefield import WIDTH

SMALL = dict(s=32,p=16,z=4,blocks=1,depth=1)
FULL = dict(s=256,p=128,z=32,blocks=48,depth=12)
REFERENCE = dict(T0=298.15,P0=1.,dielectric=78.5)


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def state_file(path, payload):
    root = Path(__file__).resolve().parents[1]
    path = Path(path).resolve()
    require(root not in path.parents,'Keep training state outside the source directory')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(payload,f)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_model(path,device,*,with_support=False):
    saved = torch.load(path,weights_only=True,map_location='cpu')
    require(saved['version'] in (3,4,5) and saved['config'] in (FULL,SMALL),'Unknown model layout')
    model = Antaeus(**saved['config'])
    model.load_state_dict(saved['ema'],strict=True)
    if not with_support:
        saved.pop('refreshed',None)
    for key in ('model','ema','optimizer','reference_decoder','discriminator','discriminator_optimizer','restart'):
        saved.pop(key,None)
    return model.to(device).eval(),saved


def condition_of(row):
    c = Conditions(*(float(row[k]) for k in ('T','pH','I','D','P')))
    require(np.isfinite(c).all() and c.T>0 and c.salt>=0 and c.denaturant>=0,'Condition values')
    return c


def site_data(p,sites):
    require(len(set(sites))==len(sites) and all(0<=i<len(p.sequence) and
            p.sequence[i] in 'DEHKRCY' for i in sites),'Titratable residue positions')
    loc = p.tokens.new_tensor(sites)
    charge = torch.tensor([-1. if p.sequence[i] in 'DECY' else 0. for i in sites],device=loc.device)
    return loc,charge


def energy(model,p,s,z,frames,sites,c,reference):
    loc,charge = site_data(p,sites)
    fields = model.fields(z,s,loc)
    select = frames[:,p.ca[loc]]
    d = torch.cdist(select,select,compute_mode='donot_use_mm_for_euclid_dist')
    return free_energy(fields,c,d,charge,**reference),fields


def dataset(path,device):
    with np.load(path,allow_pickle=False) as f:
        p = Protein(str(f['sequence'].item()),torch.from_numpy(f['xyz']),
                    torch.tensor(f['msa'],dtype=torch.long) if 'msa' in f else None)
        arrays = {k:torch.tensor(f[k],device=device,dtype=torch.float32)
                  for k in f.files if k not in ('sequence','xyz','msa')}
    require(all(torch.isfinite(v).all() for v in arrays.values()),'Non-finite training targets')
    return p.to(device),arrays


def prepare(path,omit):
    cfg = json.loads(path.read_text())
    require(omit is None or omit in MODALITIES,'Invalid LOMO modality')
    require(cfg.get('profile') in ('paper','test'),'Choose paper or test profile')
    small = cfg['profile']=='test'
    cfg['family_counts'] = validate_partitions(cfg['records'],FAMILY_RATIOS,paper=not small)
    profile = cfg.get('instrument_profile','manuscript')
    media = sorted({r['operator']['medium'] for r in cfg['records']
                    if r['split']=='train' and r.get('stage')==2 and r.get('source')!=omit
                    and r.get('operator',{}).get('type')=='RDC' and 'medium' in r['operator']})
    cfg['instrument_config'] = dict(profile=profile,media=media)
    calibration = Instruments(**cfg['instrument_config'])
    ids,excluded,seqs,held = set(),set(),{},set()
    groups = defaultdict(list)
    slot_keys = {}
    checksums = {}
    supports = {}
    spec_cache = {}
    mapping = None
    for row in cfg['records']:
        key,split = row['id'],row['split']
        if split!='train':
            excluded.add(key)
            held.add(row['sequence_sha256'].lower())
            continue
        require(row.get('parent') not in PARENTS,'Held-out parent')
        ids.add(key)
        if row['source']==omit:
            continue
        stage = row['stage']
        require(stage in range(6),'Unknown stage')
        row['condition'] = tuple(condition_of(row))
        f = (path.parent/row['file']).resolve()
        if f not in checksums:
            checksums[f] = digest(f)
        require(row['sha256']==checksums[f],'Training input fingerprint mismatch')
        row['path'] = f
        with np.load(f,allow_pickle=False) as data:
            from hashlib import sha256
            sequence = str(data['sequence'].item())
            seq = sha256(sequence.encode('ascii')).hexdigest()
            row['bucket'] = next((n for n in (96,160,256,384,512,768) if len(sequence)<=n),None)
            require(row['bucket'] is not None,'Split domains longer than 768 residues')
            if stage in (2,3,5):
                check_support(supports,row,data)
            if stage==4:
                require(len(data['xyz']) in (64,512),'Expected 64 training frames or a 512-anchor kinetic grid')
                require(row.get('eta',0)>0 and row.get('eta0',0)>0,'Positive kinetic viscosities required')
                faces = data['faces']
                require(faces.ndim==2 and faces.shape[1]==2 and len(faces)>0 and
                        np.issubdtype(faces.dtype,np.integer) and faces.min()>=0 and faces.max()<len(data['xyz'])
                        and data['area'].shape==(len(faces),),'Invalid face indices or areas')
                require(len(np.unique(np.sort(faces,axis=1),axis=0))==len(faces),'Duplicate kinetic faces')
                require(data['volume'].shape==data['A'].shape==data['B'].shape==(len(data['xyz']),),
                        'Kinetic grid must match volumes and boundary labels')

            require(seqs.setdefault(key,seq)==seq,'Multiple sequences for one system')
            if row['source']=='mdCATH':
                if 'temperature' in data:
                    require(np.isclose(float(data['temperature']),row['T']),'Temperature mismatch')
            if stage<=1 and row['source']=='mdCATH':
                require(float(data['frame_ns'])>0 and np.isclose(float(data['frame_ns'])*row['lag_frames'],2.)
                        and row['lag_frames']>0,'Time-lag spacing')
                row['pairs'] = 2 if small else 8
            if 'operator' in row and row['source']!='stability':
                require('noise' in data and data['noise'].shape==data['xyz'].shape,'Decoder noise shape')
            if stage==2:
                row['conformations'] = len(data['xyz'])
            if stage==5:
                require('features' in data and 'prior_logits' in data,'Distillation frame pool')
                if not small:
                    require(data['features'].shape==(64,WIDTH),'Expected 12,032 force-field features')
                    require('md_config' in row and 'md_sha256' in row,'Stage 5 simulation mapping required')
                    key_md = row['id'],row['condition']
                    if key_md not in spec_cache:
                        spec_cache[key_md] = row['md_sha256'],md_spec(row,path.parent,digest)
                    checksum,spec = spec_cache[key_md]
                    require(row['md_sha256']==checksum and len(spec['protein_atoms'])==data['xyz'].shape[1],
                            'Inconsistent simulation metadata')
                    layout = spec['cmap_types'],spec['pair_types']
                    if mapping is None:
                        mapping = layout
                    require(layout==mapping,'Inconsistent shared force-field types')
                    row['_md'] = spec
        if stage in (2,3,5):
            require(row['source'] in MODALITIES and row.get('weight',1.)>0,'Alignment source')
        if not small and stage in (2,3,5):
            require('operator' in row,'Paper alignment needs the physical operator, not cached predictions')
        if 'operator' in row:
            calibration.check(row['operator'])
            require(stage in (2,3,5),'Online readout stage')
            kind = row['operator']['type']
            source = 'PRE/NOE/RDC' if kind in ('PRE','NOE','RDC') else kind
            require(source==row['source'] and source in MODALITIES,'Operator modality mismatch')
            if source in ('CS-NMR','CS-SC'):
                slot = (source,row['operator']['nucleus'])
                keypair = (row['operator']['element'],row['proxy_sha256'])
                require(slot_keys.setdefault(slot,keypair)==keypair,'Inconsistent nucleus or proxy in a shift slot')
                proxy = (path.parent/row['operator']['proxy']).resolve()
                require(digest(proxy)==row['proxy_sha256'],'Chemical-shift proxy mismatch')
                row['operator']['proxy'] = str(proxy)
        if stage==5:
            row.setdefault('ridge',.05)
        groups[stage].append(row)
    require(ids.isdisjoint(excluded) and held.isdisjoint(seqs.values()),'Held-out system or sequence')
    require(set(groups)==set(range(6)),'Missing stage after modality exclusion')
    if not small:
        require('initial_trunk' in cfg and 'trunk_sha256' in cfg and
                digest(path.parent/cfg['initial_trunk'])==cfg['trunk_sha256'],'Trunk fingerprint')
    require(len(groups[3])%2==0,'Unpaired condition')
    groups[3] = [groups[3][i:i+2] for i in range(0,len(groups[3]),2)]
    for stage,rows in groups.items():
        for r in rows:
            if stage==3:
                check_batch(r,stage,ids,excluded,omit)
                check_pair(*r)
            else:
                check_batch([r] if small else [r]*{0:32,2:16}.get(stage,1),stage,ids,excluded,omit,small=small)
    if cfg['profile']=='paper':
        require(held and len({r['id'] for r in groups[0]})>=32 and
                len({r['id'] for r in groups[2]})>=16,'Insufficient paper batches or exclusions')
        require({r['source'] for r in groups[2]}==set(MODALITIES)-{omit},'Nine alignment modalities')
        require({r['source'] for r in groups[1]}=={'mdCATH',*FAMILY_RATIOS},'Stage 1 supervision')
        for stage,rows in groups.items():
            needed = 32 if stage<2 else 16
            require(len({(r[0] if stage==3 else r)['id'] for r in rows})>=needed,
                    f'Insufficient distinct systems in stage {stage}')
    return cfg,groups,ids,excluded


@torch.no_grad()
def fit_rdc_start(calibration,rows,device):
    """Initialize per-medium alignment from stage 2 training structures by weighted SVD."""
    from .observables import rdc_basis,average
    from .operators import aligned
    if not hasattr(calibration,'rdc_base'):
        return
    for k,medium in enumerate(calibration.media):
        blocks,labels = [],[]
        for row in rows:
            op = row.get('operator',{})
            if op.get('type')!='RDC' or op.get('medium')!=medium:
                continue
            require(row['split']=='train' and row['stage']==2,'RDC fit outside stage 2')
            p,d = dataset(row['path'],device)
            i,j = torch.tensor(op['pairs'],device=device).T
            frames = aligned(p.xyz,p.ca)
            w = d['prior_logits'].softmax(0)
            basis = rdc_basis(frames[:,i]-frames[:,j])
            keep = VarianceGate(w,row.get('min_variance')).observe(basis,components=1)
            if not keep.any():
                continue
            design = average(w,basis)
            scale = d['sigma'].expand_as(d['target']).clamp_min(max(1.,row['floor']))
            blocks.append(design[keep]/scale[keep,None])
            labels.append(d['target'][keep]/scale[keep])
        if not blocks:
            continue
        A,y = torch.cat(blocks).double(),torch.cat(labels).double()
        require(torch.linalg.matrix_rank(A)==5,'RDC alignment requires five independent directions')
        calibration.rdc_base[k].copy_(torch.linalg.pinv(A)@y)


def feature_loss(model,p,s,z,f,d,row):
    source = row['source']
    if source=='mdCATH':
        prediction = f-f.mean()
        target = d['G']-d['G'].mean()
    else:
        prediction = {'PKAD':z.pKa,'calorimetry':z.Cp,'m':z.m}[source]
        target = d['target']
    require(prediction.shape==target.shape,'Field label shape')
    return observation(prediction,target,d['sigma'],row['floor'])


def kinetic_loss(model,z,d,row,reference,s,G):
    """Reversible finite-volume generator and Dirichlet committor (Algorithm 6)."""
    D = model.diffusion(z,row['T'],reference['T0'],row['eta'],row['eta0'],pooled=s.mean(0))
    i,j = d['faces'].long().T
    area,volume = d['area'].double(),d['volume'].double()
    A,B = d['A'].bool(),d['B'].bool()
    require(A.any() and B.any() and not (A&B).any() and (area>0).all()
            and (volume>0).all() and (i!=j).all(),'Kinetic geometry')
    delta = (z[i]-z[j]).double()
    length = delta.norm(dim=1).clamp_min(1e-10)
    normal = delta/length[:,None]
    mobility = torch.einsum('ij,ijk,ik->i',normal,(D[i]+D[j]).double()/2,normal)
    density = (-G.double()/(R*row['T'])).softmax(0)
    mass = density*volume
    conductance = area*mobility*(density[i]*density[j]).sqrt()/length
    eye = torch.eye(len(z),device=z.device,dtype=torch.double)
    inc = eye[i]-eye[j]
    L = inc.T@(inc*conductance[:,None])
    if row['source']=='folding-rate':
        free = ~(A|B)
        q = B.double()
        if free.any():
            q[free] = torch.linalg.solve(L[free][:,free],-L[free][:,B].sum(1))
        rate = -(L@q)[A].sum()/(mass@(1-q))
    else:
        spectrum = torch.linalg.eigvalsh(L/(mass[:,None]*mass[None,:]).sqrt())
        rate = spectrum[row.get('mode',1)]
    return observation(rate,d['target'].reshape(()),d['sigma'].reshape(()),row['floor'])


def live_readout(model,p,s,z,w,row,d,fields,f,c,reference,small,calibration,frozen,cache):
    from .observables import ensemble_readouts
    op = calibration(dict(row['operator'],name='value'))
    if row['source']=='stability':
        frames = p.xyz
    else:
        if 'support' not in cache:
            cache['support'] = Support(model,p,s,z,d['noise'],w,row.get('strength',.5),2 if small else 16,frozen)
        support = cache['support']
        frames = support.frames
    if op['type']=='RDC' and calibration.profile=='table16' and row['stage']==2:
        op.pop('tensor',None)
        op['observed'] = d['target'].detach().tolist()
    def at(T):
        loc,charge = site_data(p,row.get('sites',[]))
        points = p.xyz[:,p.ca[loc]]
        distances = torch.cdist(points,points,compute_mode='donot_use_mm_for_euclid_dist')
        return free_energy(fields,c._replace(T=T),distances,charge,**reference)
    context = dict(fields=fields,G=f,condition=c,energy_at=at)
    # Basin thermodynamics bypasses the coordinate expectation in Algorithm 7.
    gate = None if row['source']=='stability' else VarianceGate(w,row.get('min_variance'))
    with torch.autocast('cuda',enabled=False):
        def observe(x,weights):
            return ensemble_readouts(x.float(),weights.float(),p,[op],context,tensors=True,gate=gate)['value']
        if gate is not None and cache.get('two_pass') and torch.is_grad_enabled():
            gate.reference = frames[0].detach()
            with torch.no_grad():
                pred = observe(frames,w)
            if gate.mask is not None and gate.mask.any():
                gate.replay()
                pred = observe(*support.subset(w))
                require(gate.cursor==len(gate.means)>0,'Incomplete observable replay')
        else:
            pred = observe(frames,w)
    mask = torch.ones_like(pred,dtype=torch.bool) if gate is None else gate.mask
    require(mask is not None and mask.shape==pred.shape,'Missing or incompatible frame variance')
    return pred,op,mask


class Curriculum:
    def __init__(self,device,reference,omit,small,discriminator=None):
        self.discriminator = discriminator
        self.rank,self.size = ((torch.distributed.get_rank(),torch.distributed.get_world_size())
                               if torch.distributed.is_initialized() else (0,1))
        self.frozen = None
        self.batch_seed = 0
        self.pair_rng = torch.Generator()
        self.phi = None
        self.refreshed = {}
        self.ess = []
        self.device,self.reference,self.omit,self.small = device,reference,omit,small

    def pretrain(self,model,rows):
        from .parallel import gather_pairs
        rank,size = self.rank,self.size
        earlier,later,used,contexts = [],[],[],[]
        count = 2 if self.small else 8
        total = count*len(rows)
        for i,row in enumerate(rows):
            slots = [j for j in range(count) if (i*count+j)%size==rank]
            if not slots:
                continue
            p,_ = dataset(row['path'],self.device)
            lag = row['lag_frames']
            n = len(p.xyz)-lag
            require(n>=count,'Insufficient time-lagged pairs')
            self.pair_rng.manual_seed(self.batch_seed+i)
            ix = torch.randperm(n,generator=self.pair_rng)[:count][slots].to(self.device)
            used.extend([i*count+j for j in slots])
            earlier.append(model.encoder.raw(p.backbone(p.xyz[ix])))
            later.append(model.encoder.raw(p.backbone(p.xyz[ix+lag])))
            contexts.append((p,ix))
        idx = torch.tensor(used,device=self.device,dtype=torch.long)
        def join(rows):
            raw = torch.cat(rows) if rows else model.encoder.readout.bias.new_empty(0,len(model.encoder.readout.bias))
            return gather_pairs(raw.float(),idx,total)
        a,b = join(earlier),join(later)
        model.encoder.fit_whitening(a.detach())
        first,last = [model.encoder.whiten(t).float() for t in (a,b)]
        losses = []
        for (p,ix),codes in zip(contexts,first[idx].split([len(ix) for p,ix in contexts])):
            s = p.representations(model)
            for frame,z in zip(p.xyz[ix],codes):
                losses.append(flow_loss(model.decoder,torch.randn_like(frame),frame,z,s,p.types,p.residue,p.pair))
        score = vamp2(first,last)
        # Each rank differentiates only its own rows of the global VAMP statistic.
        score = score-score.detach()+score.detach()/size
        return objective(flow=sum(losses)/total,vamp=score)

    def loss(self,model,calibration,rows):
        self.ess = []
        stage = rows[0]['stage']
        if stage==0:
            return self.pretrain(model,rows)
        width = 2 if stage==3 else 1
        losses = []
        for i in range(0,len(rows),width):
            group = ordered([r.get('modalities',[r]) for r in rows[i:i+width]])
            shared = {}
            require(len({len(side) for side in group})==1,'Mismatched condition modalities')
            parts = []
            for k,paired in enumerate(zip(*group)):
                require(len({r['source'] for r in paired})==1,'Unmatched readout')
                parts.append(self.component(model,calibration,paired,include_prior=k==0,shared=shared))
            supports = [v['support'] for v in shared.values() if 'support' in v]
            losses.append(alignment_loss(sum(parts),supports))
        value = torch.stack(losses).mean()
        if stage==2:
            value = value+calibration.penalty()
        return value

    def component(self,model,calibration,rows,include_prior,shared=None):
        if len(rows)==2 and rows[0]['stage']==3:
            check_pair(*rows)
        single = shared is None
        if single:
            shared = {}
        stage = rows[0]['stage']
        terms,values,targets,ess,masks = [],[],[],[],[]
        for row in rows:
            p,d = dataset(row['path'],self.device)
            c = condition_of(row)
            key = row['id'],c
            cache = shared.setdefault(key,{'two_pass':not single})
            refresh = self.refreshed.get((row['id'],tuple(c))) if stage==5 else None
            if refresh is not None and 'state' not in cache:
                xyz = refresh['xyz'].to(p.xyz)
                require(xyz.shape==p.xyz.shape,'Refreshed frame support')
                if 'old_z' not in cache:
                    with torch.no_grad():
                        cache['old_z'] = p.latent(model,None,p.xyz)
                p.xyz = xyz-xyz.mean(1,keepdim=True)
            if 'state' in cache:
                p,s,z,f,fields = cache['state']
            else:
                s = p.representations(model)
            if stage==1 and row['source']=='mdCATH':
                lag = row['lag_frames']
                count = 2 if self.small else 8
                require(len(p.xyz)>=lag+count,'Stage 1 lagged pairs')
                ix = torch.randperm(len(p.xyz)-lag,device=self.device)[:count]
                index = torch.cat([ix,ix+lag])
                p.xyz = p.xyz[index]
                d['G'] = d['G'][index]
                if d['sigma'].numel()>1:
                    d['sigma'] = d['sigma'][index]
            if 'state' not in cache:
                z = p.latent(model,s,p.xyz)
                f,fields = energy(model,p,s,z,p.xyz,row.get('sites',[]),c,self.reference)
                cache['state'] = p,s,z,f,fields
            # One Monte Carlo CFM term per system and condition. Stage 2 freezes the decoder.
            if stage!=2 and include_prior:
                indices = torch.randperm(len(z),device=z.device)[:min(8 if stage==1 else 1,len(z))]
                cfm = torch.stack([flow_loss(model.decoder,torch.randn_like(p.xyz[j]),p.xyz[j],
                                           z[j],s,p.types,p.residue,p.pair) for j in indices]).mean()
            else:
                cfm = z.new_zeros(())
            if stage==4:
                terms.append(objective(flow=cfm,kinetics=kinetic_loss(model,z,d,row,self.reference,s,f)))
                continue
            if stage==1:
                terms.append(cfm+feature_loss(model,p,s,fields,f,d,row))
                continue
            logw = (-f/(R*c.T)).log_softmax(0)
            prior = d['prior_logits']
            require(prior.shape==f.shape,'Ensemble prior dimensions')
            if refresh is not None:
                # Direct samples already follow the corrected force field.
                prior = torch.zeros_like(prior)
                if row['source']=='stability':
                    nearest = torch.cdist(z.detach(),cache['old_z']).argmin(1).tolist()
                    op = row['operator']
                    row = dict(row,operator=dict(op,folded=[op['folded'][j] for j in nearest]))
            elif stage==5 and self.phi is not None:
                prior = prior-(d['features']@self.phi.to(prior))/(R*c.T)
            w = logw.exp()
            fraction = float(1/(len(w)*w.detach().square().sum()))
            ess.append(fraction)
            target = d['target']
            sigma = d['sigma'].expand_as(target)
            floor = row['floor']
            likelihood = f.new_zeros(())
            if 'operator' in row:
                pred,op,mask = live_readout(model,p,s,z,w,row,d,fields,f,c,self.reference,self.small,
                                       calibration,self.frozen,cache)
                require(pred.shape==target.shape,'Live readout dimensions')
                floor = noise_floor(op,target,floor)
                sigma = torch.maximum(sigma,torch.as_tensor(floor,device=sigma.device,dtype=sigma.dtype))
                if op['type']=='SAXS':
                    # A scale and an intercept require at least three usable intensities.
                    if mask.sum()<3 or pred[mask].detach().max()==pred[mask].detach().min():
                        mask = torch.zeros_like(mask)
                    else:
                        fitted = profile_curve(pred[mask],target[mask],sigma[mask])
                        pred = torch.zeros_like(pred).masked_scatter(mask,fitted)
                if op['type']=='EM-HET' and 'noise_scale' in op:
                    adjusted = (d['sigma'].expand_as(target)*op['noise_scale']).clamp_min(floor)
                    if mask.any():
                        likelihood = (adjusted[mask]/sigma[mask]).log().mean()
                    sigma = adjusted
                if op['type']=='PRE' and mask.any():
                    require((target>0).all() and (pred>0).all(),'Positive relaxation rates required')
                    sigma = sigma/target
                    target,pred = target.log(),pred.log()
            else:
                require(self.small,'Cached predictions cannot calibrate physical instruments')
                h = d['readout']
                require(len(h)==len(f) and h.shape[1:]==target.shape,'Cached readout dimensions')
                mean = torch.tensordot(w,h,dims=1)
                mask = VarianceGate(w,row.get('min_variance')).observe(h)
                pred = mean
                sigma = sigma.clamp_min(floor)
            if mask.any() and fraction>=.1:
                measured,generated,errors = target[mask],pred[mask],sigma[mask]
                obs = observation(generated,measured,errors,1e-12)+likelihood
                if stage==2 and self.discriminator is not None:
                    require(row['source']!=self.omit,'Excluded discriminator modality')
                    obs = obs+self.discriminator.compare(row,s,c,z,w,generated,measured,errors)
            else:
                obs = f.sum()*0
            kl = logw.exp()@(logw-prior.log_softmax(0))
            obs = obs*row.get('weight',1.)
            terms.append(objective(flow=cfm,observations={row['source']:obs},maxent=int(include_prior)*kl*(1.5 if .1<=fraction<=.3 else 1.),omit=self.omit))
            masks.append(mask)
            values.append(pred)
            targets.append(target)
        self.ess.extend(ess)
        loss = torch.stack(terms).mean()
        if stage==3:
            pairs = []
            for i in range(0,len(rows),2):
                require(masks[i].shape==masks[i+1].shape,'Mismatched paired readouts')
                both = masks[i] & masks[i+1]
                if min(ess[i:i+2])<.1 or not both.any():
                    continue
                pair_sigma = torch.as_tensor(rows[i]['pair_sigma'],device=values[i].device,
                                             dtype=values[i].dtype).expand_as(values[i])
                pairs.append(observation(values[i+1][both]-values[i][both],
                                         targets[i+1][both]-targets[i][both],
                                         pair_sigma[both],rows[i]['floor']))
            if pairs:
                loss = loss+objective(condition=torch.stack(pairs).mean())
        if single:
            return alignment_loss(loss,[v['support'] for v in shared.values() if 'support' in v])
        return loss


def draw(rows,stage,small,rng):
    by_bucket = defaultdict(lambda:defaultdict(list))
    for entry in rows:
        r = entry[0] if stage==3 else entry
        by_bucket[r['bucket']][r['id']].append(entry)
    n = 1 if small else (32 if stage<2 else 16)
    # Merge sparse bins with a nearest neighbour until each can yield a full batch.
    while len(by_bucket)>1 and min(map(len,by_bucket.values()))<n:
        k = min(by_bucket,key=lambda k:(len(by_bucket[k]),k))
        neighbor = min((j for j in by_bucket if j!=k),key=lambda j:(abs(k-j),j))
        for key,v in by_bucket.pop(k).items():
            by_bucket[neighbor][key].extend(v)
    pools = list(by_bucket.values())
    require(pools and min(map(len,pools))>=n,'Insufficient distinct systems')
    pool = rng.choices(pools,weights=[len(v) for v in pools])[0]
    def weight(key):
        return len({(r[0] if stage==3 else r)['source'] for r in pool[key]})**.5
    selected = (rng.sample(sorted(pool),n) if stage<2 else
                sorted(pool,key=lambda k:rng.random()**(1/weight(k)),reverse=True)[:n])
    batch = []
    for k in selected:
        options = pool[k]
        if stage<2:
            temperature = rng.choice(sorted({r['T'] for r in options}))
            batch.append(rng.choice([r for r in options if r['T']==temperature]))
        elif stage==4:
            batch.append(rng.choice(options))
        else:
            def key(entry):
                return tuple(r.get('condition',()) for r in (entry if stage==3 else [entry]))
            condition = rng.choice(list(dict.fromkeys(map(key,options))))
            matches = sorted((r for r in options if key(r)==condition),key=lambda v:channel(v[0] if stage==3 else v))
            for side in (zip(*matches) if stage==3 else [matches]):
                batch.append(dict(side[0],modalities=list(side)))
    return batch


def train(path,out,device='cpu',seed=0,omit=None,resume=None,limit=None):
    """Run a manifest through all stages. Restore RNG before choosing the next batch."""
    require(limit is None or limit>0,'Step limit')
    from .parallel import initialize
    rank,size = initialize(device)
    cfg,groups,ids,excluded = prepare(path,omit)
    if size>1:
        signatures = [None]*size
        torch.distributed.all_gather_object(signatures,(digest(path),omit,seed,limit))
        require(len(set(signatures))==1,'Distributed run settings differ')
    small = cfg['profile']=='test'
    config = SMALL if small else FULL
    budgets = [1]*5+[3] if small else list(STEPS)
    reference = {**REFERENCE,**cfg.get('reference',{})}
    seed_all(seed)
    rng = random.Random(seed)
    model = Antaeus(**config).to(device)
    if not resume and 'initial_trunk' in cfg:
        init = path.parent/cfg['initial_trunk']
        require(digest(init)==cfg['trunk_sha256'],'Trunk fingerprint')
        model.trunk.load_state_dict(torch.load(init,map_location=device,weights_only=True),strict=True)
    options = cfg.get('discriminator',{})
    require(isinstance(options,dict) and set(options)<={'hidden','weight'},'Discriminator configuration')
    disc_cfg = dict(hidden=options.get('hidden',128),weight=options.get('weight',1.))
    critic = AlignmentDiscriminator(config['s'],config['z'],device,**disc_cfg)
    trainer = Trainer(model,Instruments(**cfg['instrument_config']).to(device),ids,excluded,omit,
                      small=small,discriminator=critic)
    runner = Curriculum(device,reference,omit,small,discriminator=critic)
    run = dict(version=5,discriminator_config=disc_cfg,instrument_config=cfg['instrument_config'],world_size=size,manifest=digest(path),config=config,seed=seed,omit=omit,budgets=budgets,
               reference=reference,profile=cfg['profile'])
    seed_all(seed+rank)
    start,count,history = 0,0,[]
    restart,lag_statistics,accepted = None,None,0
    previous = None
    if resume:
        previous = torch.load(resume,map_location='cpu',weights_only=True)
        require(all(previous[k]==v for k,v in run.items()),'Resume metadata differs')
        model.load_state_dict(previous['model'])
        trainer.ema.load_state_dict(previous['ema'])
        trainer.instruments.load_state_dict(previous['instrument'])
        critic.model.load_state_dict(previous['discriminator'],strict=True)
        start,history = previous['stage'],previous['history']
        runner.phi = previous['phi']
        runner.refreshed = previous['refreshed']
        restart,lag_statistics,accepted = previous['restart'],previous['lag_statistics'],previous['accepted']
        if start>=3:
            require(previous['reference_decoder'] is not None,'Missing reference for adjoint matching')
            runner.frozen = freeze_reference(model.decoder,previous['reference_decoder'])
        rng.setstate(previous['sampler'])
        if size>1:
            part = torch.load(Path(str(resume)+f'.rank{rank}'),map_location='cpu',weights_only=True)
            require(part['index']==(run,previous['stage'],previous['step'],rank),'Wrong optimizer shard')
            previous.update(part)
        torch.set_rng_state(previous['rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(previous['cuda_rng'])
        require(not previous['finished'],'Run already complete')
    if rank==0:
        require(not out.exists(),'Run directory must be new')
        out.mkdir(parents=True,mode=0o700)
    if size>1:
        torch.distributed.barrier()
    for stage in range(start,6):
        if stage==2 and previous is None:
            fit_rdc_start(trainer.instruments,groups[2],device)
        if stage==3 and runner.frozen is None:
            runner.frozen = freeze_reference(model.decoder)
        if stage==4 and previous is None:
            calibrate(trainer.ema,groups[0],device,reference,initialize=True)
            model.diffusion.load_state_dict(trainer.ema.diffusion.state_dict())
        trainer.begin(stage)
        if previous is not None:
            trainer.step = previous['step']
            trainer.optimizer.load_state_dict(previous['optimizer'])
            if stage==2:
                critic.optimizer.load_state_dict(previous['discriminator_optimizer'])
            previous = None
        while trainer.step<budgets[stage]:
            if stage==5 and trainer.step%(budgets[5]//3)==0:
                cycle = trainer.step//(budgets[5]//3)+1
                # The frozen student first supplies teacher moments. Reset the pretrained
                # modules only after the teacher has produced this round's prior.
                runner.phi,accepted,runner.refreshed = teacher_update(
                    trainer.ema,groups[5],device,reference,runner.phi,
                    out/f'round-{cycle}',seed+cycle*100003,small,runner.refreshed)
                for name,params in restart.items():
                    getattr(model,name).load_state_dict(params)
                    getattr(trainer.ema,name).load_state_dict(params)
                offset = trainer.step
                trainer.begin(stage)
                trainer.step = offset
            rows = draw(groups[stage],stage,small,rng)
            runner.batch_seed = seed+trainer.step*len(rows)
            runner.ess = []
            loss = trainer.update(rows,runner.loss)
            count += 1
            end = trainer.step==budgets[stage]
            loop_event = {}
            if stage==0 and end:
                restart = {name:{k:v.detach().cpu().clone() for k,v in getattr(model,name).state_dict().items()}
                           for name in ('trunk','encoder','decoder')}
            if stage==4 and end:
                # The field and diffusion heads have no trained stage-0 state.
                for name in ('fields','diffusion'):
                    restart[name] = {k:v.detach().cpu().clone() for k,v in getattr(trainer.ema,name).state_dict().items()}
            if stage==5 and trainer.step%(budgets[5]//3)==0:
                loop_event = dict(round=trainer.step//(budgets[5]//3),accepted=accepted,
                                  refreshed=len(runner.refreshed))
            if loop_event or (end and stage<5):
                lag_statistics = calibrate(trainer.ema,groups[0],device,reference)
            if loop_event or trainer.step==1 or end or trainer.step%100==0 or count==limit:
                event = dict(**loop_event,stage=stage,step=trainer.step,loss=loss,
                             lr=learning_rate(stage,trainer.step-1))
                if size>1:
                    combined = [None]*size
                    torch.distributed.all_gather_object(combined,runner.ess)
                    runner.ess = [x for local in combined for x in local]
                if runner.ess:
                    event.update(min_ess_fraction=min(runner.ess),
                                 collapsed=sum(v<.1 for v in runner.ess))
                if stage==2:
                    event.update(critic.metrics)
                history.append(event)
                if rank==0:
                    with (out/'metrics.jsonl').open('a') as f:
                        print(json.dumps(event,allow_nan=False),file=f)
            if loop_event or end or count==limit or trainer.step%10000==0:
                state = dict(**run,restart=None if stage==5 and end else restart,lag_statistics=lag_statistics,
                             refreshed=runner.refreshed,accepted=accepted,stage=stage,step=trainer.step,finished=stage==5 and end,
                             reference_decoder=runner.frozen.state_dict() if runner.frozen is not None else None,
                             model=model.state_dict(),ema=trainer.ema.state_dict(),
                             discriminator=critic.model.state_dict(),
                             discriminator_optimizer=critic.optimizer.state_dict() if stage==2 else None,
                             instrument=trainer.instruments.state_dict(),optimizer=trainer.optimizer.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else [],
                             history=history,sampler=rng.getstate(),phi=runner.phi)
                if not small or count==limit or state['finished']:
                    destination = out/f's{stage}-{trainer.step}.pt'
                    if size>1:
                        part = {k:state.pop(k) for k in ('optimizer','discriminator_optimizer','rng','cuda_rng')}
                        part['index'] = (run,stage,trainer.step,rank)
                        state_file(str(destination)+f'.rank{rank}',part)
                        torch.distributed.barrier()
                    if rank==0:
                        state_file(destination,state)
                    if size>1:
                        torch.distributed.barrier()
                del state
            if count==limit:
                return history
    return history
