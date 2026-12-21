"""Frozen frame supports and matched experimental channels."""
import hashlib
import json
import numpy as np
from .cohorts import require


def fingerprint(value):
    a = np.ascontiguousarray(value)
    return a.shape,a.dtype.str,hashlib.sha256(a.tobytes()).digest()


def check_support(index,row,data):
    """One ordered support and one prior for each system at each condition."""
    key = row['stage'],row['id'],row['condition']
    previous = index.setdefault(key,{})
    keys = ['xyz','prior_logits']
    if row['stage']==5:
        keys.append('features')
    if 'operator' in row and row['source']!='stability':
        keys.append('noise')
    require('target' in data and 'sigma' in data,'Missing experimental readout')
    row['_shape'] = data['target'].shape
    require(data['prior_logits'].shape==(64,) and np.isfinite(data['prior_logits']).all(),
            'Expected one finite prior logit per frame')
    require(np.isfinite(data['target']).all() and np.isfinite(data['sigma']).all()
            and (data['sigma']>=0).all() and np.broadcast_shapes(data['sigma'].shape,row['_shape'])==row['_shape'],
            'Incompatible measurements or noise scales')
    for name in keys:
        require(name in data and data[name].ndim>0 and len(data[name])==64,f'{key}: invalid {name} support')
    for name in keys+['msa']:
        signature = fingerprint(data[name]) if name in data else None
        require(previous.setdefault(name,signature)==signature,f'{key}: inconsistent {name} across modalities')
    for name,default in [('sites',[]),('strength',.5)]:
        value = row.get(name,default)
        require(previous.setdefault(name,value)==value,f'{key}: inconsistent {name} across modalities')


def channel(row):
    """Identify the measured quantity independently of the condition or observed value."""
    op = row.get('operator',{})
    names = ('type','atoms','pairs','nucleus','element','medium','q','pixel','grid',
             'unit','units','channels','site','seconds','omega','acceptors','dihedrals',
             'hbond','label_site','observable','measurement_id')
    spec = {k:op[k] for k in names if k in op}
    if 'label' in op:
        spec['label_frame'] = op['label'].get('frame')
    if op.get('type')=='stability':
        spec['kind'] = 'Tm' if 'bracket' in op else 'signal' if 'baseline' in op else 'G'
        spec['basin'] = op.get('basin_id',op.get('folded'))
    extra = {k:row.get(k) for k in ('measurement_id','unit','units','channels','_shape')}
    return json.dumps([row['source'],spec,extra],sort_keys=True,separators=(',',':'))


def check_pair(a,b):
    require(a['id']==b['id'] and channel(a)==channel(b),
            'Unmatched measurement across conditions (operator, probes, channels or units)')
    if 'pair_sigma' in b:
        require(a.get('pair_sigma')==b['pair_sigma'],'Conflicting paired uncertainty')
    sigma = np.asarray(a.get('pair_sigma'),dtype=float)
    require(np.isfinite(sigma).all() and (sigma>0).all(),'Positive paired uncertainty required')
    if '_shape' in a:
        require(np.broadcast_shapes(sigma.shape,a['_shape'])==a['_shape'],'Paired uncertainty shape')


def ordered(group):
    sides = [sorted(side,key=channel) for side in group]
    if len(sides)==2:
        require(len(sides[0])==len(sides[1]),'Mismatched channel counts')
        for a,b in zip(*sides):
            check_pair(a,b)
    return sides
