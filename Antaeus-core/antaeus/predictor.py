"""Local inference on an input ensemble or flow samples."""
from pathlib import Path
import torch
from .protein import read_protein
from .engine import load_model,seed_all,condition_of,site_data,energy
from .landscape import populations,free_energy,R
from .kinetics import anchors,kinetics
from .cohorts import require
from .integrity import digest


def radius(x):
    return (x-x.mean(-2,keepdim=True)).square().sum(-1).mean(-1).sqrt()


@torch.no_grad()
def member(path,checkpoint,settings,device,seed,export,chain,posterior=None):
    p = read_protein(path,chain).to(device)
    if 'msa_file' in settings:
        from .cache import alignment
        p.msa = torch.tensor(alignment(settings['msa_file'],p.sequence),device=device,dtype=torch.long)
    model,state = load_model(checkpoint,device)
    seed_all(seed)
    s = p.representations(model)
    conditions = [condition_of(v) for v in settings['conditions']]
    require(conditions,'No conditions')
    sites = settings.get('sites',[])
    loc,q = site_data(p,sites)
    if not sites:
        require(len({(c.pH,c.salt) for c in conditions})==1,'pH and salt scans require titratable sites')
    reference = state['reference']
    mode = settings.get('mode','ensemble' if p.xyz is not None and len(p.xyz)>1 else 'flow')
    require(mode in ('ensemble','flow'),'Unknown inference mode')
    requested = settings.get('readouts',[])
    from .engine import Instruments
    from .training import MODALITIES
    calibration = Instruments.restore(state,device)
    if mode=='ensemble':
        require(p.xyz is not None and len(p.xyz)>=2,'Ensemble mode needs a multi-model PDB')
        frames = p.xyz
        z = p.latent(model,s,frames)
        xyz = frames[:,p.ca[loc]]
        d = torch.cdist(xyz,xyz,compute_mode='donot_use_mm_for_euclid_dist')
        rg = radius(frames[:,p.ca])
        if export:
            p.write(export,frames)
        samples = 1
    else:
        n = settings.get('anchors',512)
        samples = settings.get('samples',64)
        require(n>0 and samples>0,'Flow budget')
        center = p.latent(model,s,p.xyz).mean(0) if p.xyz is not None else None
        z = anchors(settings,state,s,n,center)
        d,rg,examples,stored = [],[],[],[]
        for anchor in z:
            distances,values = [],[]
            for j in range(samples):
                x = model.decoder.sample(s.new_empty(len(p.atoms),3).normal_(),anchor,s,p.types,
                                         p.residue,p.edges,p.lengths,settings.get('strength',.5),p.pair)
                if requested:
                    stored.append(x)
                points = x[p.ca[loc]]
                distances.append(torch.cdist(points,points,compute_mode='donot_use_mm_for_euclid_dist'))
                values.append(radius(x[p.ca]))
                if export and j==0:
                    examples.append(x)
            d.append(torch.stack(distances).mean(0))
            rg.append(torch.stack(values).mean())
        d,rg = torch.stack(d),torch.stack(rg)
        if requested:
            frames = torch.stack(stored)
            del stored
        if export:
            p.write(export,examples)
    solve = kinetics(model,z,s,reference,settings,settings.get('states',[]))
    def evaluate(fields):
        scans = []
        for c in conditions:
            G = free_energy(fields,c,d,q,**reference)
            w = populations(G,c.T)
            require(torch.isfinite(w).all() and torch.isfinite(rg).all(),'Non-finite inference')
            result = dict(condition=c._asdict(),G_kcal_mol=G.tolist(),probability=w.tolist(),
                          mean_CA_Rg_A=float(w@rg),effective_states=float(1/(w@w)))
            if solve is not None:
                result['kinetics'] = solve(G,c.T)
            if settings.get('readouts'):
                from .observables import ensemble_readouts
                context = dict(G=G,fields=fields,condition=c,
                               energy_at=lambda T:free_energy(fields,c._replace(T=T),d,q,**reference))
                weights = w.repeat_interleave(samples)/samples
                inputs = []
                for op in requested:
                    if op['type']=='RDC' and op.get('medium') in calibration.media:
                        op = dict(op,tensor=calibration.rdc_base[calibration.media.index(op['medium'])])
                    inputs.append(op)
                raw = ensemble_readouts(frames,weights,p,inputs,context,tensors=True)
                result['observables'] = {}
                for op in requested:
                    kind,key = op['type'],op['name']
                    source = 'PRE/NOE/RDC' if kind in ('PRE','NOE','RDC') else kind
                    value = raw[key]
                    entry = dict(type=kind,value=value.tolist())
                    if source in MODALITIES and source!=state['omit'] and op.get('calibrate',True):
                        calibrated = calibration(op)
                        updated = ensemble_readouts(frames,weights,p,[calibrated],context,tensors=True)[key]
                        entry['calibrated'] = updated.tolist()
                        if 'noise_scale' in calibrated:
                            entry['noise_scale'] = float(calibrated['noise_scale'])
                    result['observables'][key] = entry
            if 'states' in settings:
                labels = settings['states']
                require(len(labels)==len(w),'State assignment length')
                result['state_probability'] = {k:float(w[[j for j,v in enumerate(labels) if v==k]].sum())
                                               for k in sorted(set(labels))}
            if 'state_probability' in result:
                from .landscape import delta_g
                for k in result['state_probability']:
                    ix = torch.tensor([v==k for v in labels],device=z.device)
                    if (~ix).any():
                        result.setdefault('state_vs_rest_kcal_mol',{})[k] = float(delta_g(G,~ix,ix,c.T))
            result.update(mean_m=float(w@fields.m),mean_volume_mL_mol=float(w@fields.volume))
            scans.append(result)
        return scans
    scans = evaluate(model.fields(z,s,loc))
    signature = digest(Path(checkpoint))
    draws = []
    if posterior is not None:
        from .uncertainty import draw_fields
        require(state['finished'],'Ensemble requires finished members')
        draws = [evaluate(h) for h in draw_fields(model.fields,z,s,loc,posterior,signature,
                 settings['uncertainty']['draws'],seed+state['seed']*100003)]
    result = dict(profile=state['profile'],completed=state['finished'],mode=mode,
                checkpoint_sha256=signature,input_sha256=digest(Path(path)),
                sequence_sha256=p.sha,residues=len(p.sequence),anchors=len(z),samples_per_anchor=samples,
                seed=seed,site_indices=sites,scans=scans)


    return result,draws,(state['seed'],state['manifest'],state['omit'],reference)


def run_inference(path,checkpoint,settings,device='cpu',seed=0,export=None,chain=None,paired=None):
    from .uncertainty import summarize
    options = settings.get('uncertainty')
    if options is None:
        return member(path,checkpoint,settings,device,seed,export,chain)[0]
    paths = [Path(checkpoint)]+list(map(Path,options['additional_members']))
    curvature = list(map(Path,options['precision_files']))
    require(len(paths)==len(curvature)==5 and isinstance(options['draws'],int) and options['draws']>0,
            'Five members and corresponding curvature files required')
    require(len({digest(f) for f in paths})==5,'Repeated ensemble member')
    draws,seeds,hashes = [],set(),[]
    for i,(ckpt,file) in enumerate(zip(paths,curvature)):
        result,samples,info = member(path,ckpt,settings,device,seed,export if i==0 else None,chain,file)
        if i==0:
            baseline,configuration = result,info[1:]
        require(info[0] not in seeds and info[1:]==configuration,'Member seed, split or reference mismatch')
        seeds.add(info[0])
        hashes.append(result['checkpoint_sha256'])
        draws.extend(samples)
    baseline['uncertainty'] = dict(method='five-member diagonal empirical-Fisher Laplace',
            member_sha256=hashes,draws_per_member=options['draws'],
            scans=[summarize(rows) for rows in zip(*draws)])
    if paired is not None:
        paired.extend(draws)
    return baseline


def perturbations(args,settings):
    """Free energy difference between predeclared basins on identical Sobol anchors."""
    import re
    from tempfile import TemporaryDirectory
    from .protein import AA
    from scipy.special import logsumexp
    p = read_protein(args.seq or args.pdb,args.chain)
    require('msa_file' not in settings,'Use matched sequence-only perturbation inputs')
    settings['mode'] = 'flow'
    settings['kinetics'] = False
    require('states' in settings and set(settings['states'])=={'A','B'},'Supply A/B anchor membership')
    def read_delta(sequence,tmp):
        tmp.write_text('>query\n'+sequence+'\n')
        samples = []
        out = run_inference(tmp,args.checkpoint,settings,args.device,args.seed,paired=samples)
        f = out['scans'][0]['G_kcal_mol']
        RT = R*settings['conditions'][0]['T']
        def logz(state):
            return logsumexp([-e/RT for e,k in zip(f,settings['states']) if k==state])
        return RT*(logz('A')-logz('B')),out['profile'],[r[0]['state_vs_rest_kcal_mol']['B'] for r in samples]
    with TemporaryDirectory() as directory:
        tmp = Path(directory)/'query.fasta'
        baseline,profile,wt = read_delta(p.sequence,tmp)
        result,intervals = {},{}
        for line in args.mutations.read_text().splitlines():
            if not line.strip():
                continue
            seq = list(p.sequence)
            seen = set()
            for part in line.strip().split(','):
                match = re.fullmatch(r'([A-Z])([1-9][0-9]*)([A-Z])',part)
                require(match is not None,'Mutation syntax')
                old,index,new = match.groups()
                i = int(index)-1
                require(i<len(seq) and i not in seen and seq[i]==old and new in AA,'Substitution')
                seen.add(i)
                seq[i] = new
            mutant,_,posterior = read_delta(''.join(seq),tmp)
            if wt:
                from .uncertainty import interval
                intervals[line] = interval([a-b for a,b in zip(posterior,wt)])
            result[line] = mutant-baseline
    output = dict(profile=profile,WT_deltaG=baseline,ddG_kcal_mol=result)
    if intervals:
        output['uncertainty'] = dict(WT_deltaG=interval(wt),ddG_kcal_mol=intervals)
    return output
