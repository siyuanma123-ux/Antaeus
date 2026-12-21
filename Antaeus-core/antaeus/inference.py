"""Condition scans, streaming coordinate sampling, reactive flux and perturbations."""
import torch
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
from .landscape import free_energy, populations
from .cohorts import require


def condition(fields,conditions,distances,q0,**reference):
    energies = [free_energy(fields,c,distances,q0,**reference) for c in conditions]
    return [(e,populations(e,c.T)) for e,c in zip(energies,conditions)]


def perturb(wild_type,mutant):
    return mutant-wild_type


@torch.no_grad()
def predict(model,sequence,msa,anchors,sites,conditions,atom_types,residue,bonds,lengths,
            strength,site_distances,q0,readout,reference,samples=64):
    """site_distances and readout act on one decoded structure at a time."""
    model.eval()
    s,pair = model.trunk(sequence,msa)
    fields = model.fields(anchors,s,sites)
    distances,observables = [],[]
    for z in anchors:
        d,h = 0.,0.
        for _ in range(samples):
            noise = s.new_empty(len(atom_types),3).normal_()
            x = model.decoder.sample(noise,z,s,atom_types,residue,bonds,lengths,strength,pair)
            d = d+site_distances(x)/samples
            h = h+readout(x)/samples
        distances.append(d)
        observables.append(h)
    scans = condition(fields,conditions,torch.stack(distances),q0,**reference)
    values = torch.stack(observables)
    return [(e,w,torch.tensordot(w,values,dims=1)) for e,w in scans]


def committor(z,D,energy,beta,faces,area,volume,A,B):
    """Finite volumes on Voronoi anchors. One face per undirected edge."""
    i,j = np.asarray(faces,int).T
    A,B = np.asarray(A,bool),np.asarray(B,bool)
    require(A.any() and B.any() and not (A&B).any(),'Disjoint nonempty boundary states')
    delta = z[i]-z[j]
    distance = np.linalg.norm(delta,axis=1)
    require((distance>0).all() and np.all(area>0) and np.all(volume>0),'Voronoi geometry')
    n = delta/distance[:,None]
    mobility = np.einsum('ij,ijk,ik->i',n,(D[i]+D[j])/2,n)
    density = np.exp(np.maximum(-beta*(energy-np.min(energy)),-300.))
    conductance = area*mobility*np.sqrt(density[i]*density[j])/distance
    L = coo_matrix((np.r_[conductance,conductance,-conductance,-conductance],
                    (np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(len(z),)*2).tocsr()
    q = B.astype(float)
    free = ~(A|B)
    if free.any():
        q[free],info = cg(L[free][:,free],-(L@q)[free],rtol=1e-8,atol=0.)
        require(info==0,'Committor convergence')
    mass = density*volume
    rate = -(L@q)[A].sum()/(mass@(1-q))
    spectrum = np.linalg.eigvalsh(L.toarray()/np.sqrt(mass[:,None]*mass[None,:]))
    return q,rate,1/spectrum[1:]
