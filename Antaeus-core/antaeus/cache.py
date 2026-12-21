"""Prepare one continuous trajectory at a single temperature and replica."""
from pathlib import Path
import io
import re
import numpy as np
from .protein import AA,topology
from .cohorts import require
from .integrity import digest


def alignment(path,sequence,seed=2):
    if str(path).endswith('.zst'):
        import zstandard as zstd
        with zstd.open(path,'rt') as f:
            lines = f.read().splitlines()
    else:
        lines = Path(path).read_text().splitlines()
    rows = []
    for line in lines:
        if line.startswith('>'):
            rows.append('')
        elif line.strip():
            require(rows,'A3M header missing')
            rows[-1] += re.sub('[a-z.]','',line.strip())
    require(rows and rows[0]==sequence and all(len(r)==len(sequence) for r in rows),'A3M query or alignment')
    alphabet = {a:i for i,a in enumerate(AA+'-X')}
    msa = np.array([[alphabet.get(c,21) for c in r] for r in rows],dtype=np.int16)
    if len(msa)>512:
        counts = np.empty(len(msa))
        for j,row in enumerate(msa):
            comparable = (msa<20)&(row<20)
            hits = ((msa==row)&comparable).sum(1)
            counts[j] = max(1,((hits>=.8*comparable.sum(1))&(hits>0)).sum())
        w = 1/counts[1:]
        index = np.random.default_rng(seed).choice(np.arange(1,len(msa)),511,replace=False,p=w/w.sum())
        msa = msa[np.r_[0,index]]
    return msa


def convert(path,group,msa,out):
    import h5py
    from .training import TEMPERATURES
    with h5py.File(path,'r') as file:
        source = file[group]
        seq = source.attrs['sequence']
        if isinstance(seq,bytes):
            seq = seq.decode()
        dt = float(source.attrs['frame_ns'])
        T = float(source.attrs['T'])
        require(dt>0 and T in TEMPERATURES and set(seq)<=set(AA),'Trajectory metadata')
        lag = int(round(2/dt))
        xyz = np.asarray(source['xyz'],np.float32)
        require(xyz.shape[1:]==(len(topology(seq)[0]),3) and np.isclose(dt*lag,2)
                and len(xyz)>=8+lag and np.isfinite(xyz).all(),'Cache geometry or lag')
        data = dict(sequence=seq,xyz=xyz,frame_ns=dt,temperature=T)
        if msa:
            data['msa'] = alignment(msa,seq)
        for key in ('G','sigma'):
            if key in source:
                data[key] = source[key][()]
    with out.open('xb') as f:
        np.savez(f,**data)
    return dict(file=out.name,T=T,lag_frames=lag,lag_ns=2,source='mdCATH',
                teacher='CHARMM22*',sha256=digest(out))
