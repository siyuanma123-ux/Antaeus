"""Offline interfaces for training, scoring and sensitivity analyses."""
import json
from pathlib import Path
import itertools
import numpy as np
from .cohorts import require

SEEDS = dict(train=0,sample=3)


def register(commands):
    sub = commands.add_parser('validate',help='Check the manifest and partitions without starting training')
    sub.add_argument('manifest',type=Path)
    sub.add_argument('--omit')
    sub = commands.add_parser('cache')
    sub.add_argument('path',type=Path)
    sub.add_argument('--group',required=True)
    sub.add_argument('--msa',type=Path)
    sub.add_argument('--out',type=Path,required=True)
    for action in ('train','predict','condition','distill','perturb'):
        sub = commands.add_parser(action)
        sub.add_argument('--out',type=Path,required=True)
        if action=='distill':
            sub.add_argument('pool',type=Path)
            sub.add_argument('--outer-iters',type=int,default=12)
            sub.add_argument('--ridge',type=float,default=.05)
            continue
        sub.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        sub.add_argument('--seed',type=int,default=SEEDS['train' if action=='train' else 'sample'])
        if action=='train':
            sub.add_argument('manifest',type=Path)
            sub.add_argument('--resume',type=Path)
            sub.add_argument('--limit',type=int)
            sub.add_argument('--omit')
        else:
            sub.add_argument('--checkpoint',required=True,type=Path)
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument('--pdb',type=Path)
            group.add_argument('--seq',type=Path)
            sub.add_argument('--chain')
            sub.add_argument('--msa',type=Path)
            sub.add_argument('--cond',default='T=298.15,pH=7,I=0.15,D=0,P=1')
            sub.add_argument('--settings',type=Path)
            sub.add_argument('--anchors',type=int)
            sub.add_argument('--per-anchor',type=int)
            sub.add_argument('--pdb-out',type=Path)
            if action=='condition':
                sub.add_argument('--scan','--grid',required=True)
            if action=='perturb':
                sub.add_argument('--mutations',type=Path,required=True)


def grid(default,scan):
    base = {k:float(v) for k,v in (p.split('=') for p in default.split(','))}
    require(set(base)=={'T','pH','I','P','D'},'Expected T,pH,I,D,P')
    axes = {}
    if scan:
        for axis in scan.split(','):
            key,spec = axis.split('=')
            require(key in base and key not in axes,'Invalid scan')
            start,stop,step = spec.split(':')
            a,b = float(start),float(stop)
            if step.startswith('log'):
                require(0<a<=b and 1<=int(step[3:])<=10000,'Geometric grid')
                axes[key] = np.geomspace(a,b,int(step[3:]))
            else:
                dx = float(step)
                require(dx>0 and 0<=(b-a)/dx<=10000,'Grid spacing')
                axes[key] = a+dx*np.arange(int(np.floor((b-a)/dx+1e-9))+1)
    return [dict(base,**dict(zip(axes,x))) for x in itertools.product(*axes.values())]


def run(args,save):
    if args.action=='validate':
        from .engine import prepare
        cfg,groups,ids,excluded = prepare(args.manifest,args.omit)
        print(json.dumps(dict(profile=cfg['profile'],training_systems=len(ids),held_out_systems=len(excluded),
              families=cfg['family_counts'],records_or_pairs={k:len(v) for k,v in groups.items()})))
        return
    if args.action=='cache':
        from .cache import convert
        print(json.dumps(convert(args.path,args.group,args.msa,args.out)))
        return
    if args.action=='train':
        from .engine import train
        history = train(args.manifest,args.out,args.device,args.seed,args.omit,args.resume,args.limit)
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank()==0:
            print(json.dumps(history[-1]))
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    require(not args.out.exists(),'Output exists')
    if args.action=='distill':
        from .loop import distill_pool
        result = distill_pool(args.pool,args.ridge,args.outer_iters,args.out)
        print(json.dumps(result))
        return
    else:
        from .predictor import run_inference
        settings = json.loads(args.settings.read_text()) if args.settings else {}
        if args.msa:
            settings['msa_file'] = str(args.msa)
        settings['conditions'] = grid(args.cond,getattr(args,'scan',None))
        if args.anchors is not None:
            settings['anchors'] = args.anchors
        if args.per_anchor is not None:
            settings['samples'] = args.per_anchor
        if args.action=='perturb':
            from .predictor import perturbations
            result = perturbations(args,settings)
        else:
            result = run_inference(args.pdb or args.seq,args.checkpoint,settings,
                                   args.device,args.seed,args.pdb_out,args.chain)
    save(args.out,result)
