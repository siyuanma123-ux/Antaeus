"""Fixed-pool teacher update with explicit moment matching and ESS controls."""
from pathlib import Path
import os
import numpy as np
from .distillation import mbar,newton,refresh,smooth_hessian
from .forcefield import WIDTH
from scipy.sparse import eye
from .cohorts import require


def distill_pool(path,ridge,iterations,output):
    require(iterations>0 and ridge>0,'Solver settings')
    root = Path(__file__).resolve().parents[1]
    require(root not in output.resolve().parents,'Keep parameters outside the source tree')
    with np.load(path,allow_pickle=False) as f:
        features,target = f['features'].astype(float),f['target'].astype(float)
        beta = float(f['beta'])
        logbase = f['logbase'].astype(float)
        if 'reduced' in f:
            logbase -= mbar(f['reduced'],f['counts'])
    require(len(features)>=50 and features.ndim==2 and target.shape==(features.shape[1],)
            and logbase.shape==(len(features),) and beta>0,'Frame pool shape')
    phi = np.zeros(len(target))
    damping = .001
    smooth = smooth_hessian((ridge,ridge,ridge)) if len(phi)==WIDTH else ridge*eye(len(phi))
    history = []
    for _ in range(iterations):
        phi,damping,accepted,_ = newton(phi,[(features,target,logbase,beta)],damping,smooth)
        w,fraction,rerun = refresh(features@phi,beta)
        history.append([float(fraction),bool(accepted)])
        require(not rerun,'Kish fraction <0.3, simulation pool needs refresh')
    require(any(x[1] for x in history),'No accepted step')
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        np.savez(f,phi=phi,history=history)
    return dict(iterations=iterations,accepted=sum(v for _,v in history),parameters=len(phi))
