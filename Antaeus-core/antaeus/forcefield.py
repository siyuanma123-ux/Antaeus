"""Linear correction basis. Energies in kcal/mol, distances in nm, angles in radians."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from .cohorts import require

WIDTH = 12032


def blocks(phi):
    phi = np.asarray(phi,dtype=float)
    require(phi.shape==(WIDTH,) and np.isfinite(phi).all(),'Expected 12,032 finite force-field coefficients')
    return phi[:11520].reshape(20,24,24),phi[11520:11952].reshape(36,6,2),phi[11952:].reshape(40,2)


@lru_cache(maxsize=1)
def cardinal():
    from scipy.interpolate import CubicSpline
    return CubicSpline(np.linspace(0,2*np.pi,25),np.eye(24)[np.arange(25)%24],axis=0,bc_type='periodic')


def terms(spec,name):
    width,count = {'cmap':(9,20),'chi':(5,36),'nbfix':(3,40)}[name]
    raw = np.asarray(spec.get(name,[]))
    if raw.size==0:
        return np.empty((0,width),dtype=int)
    require(raw.ndim==2 and raw.shape[1]==width and np.issubdtype(raw.dtype,np.integer)
            and raw.min()>=0 and raw[:,0].max()<count,f'Invalid {name} indices')
    return raw


def features(x,box,spec):
    """Evaluate T(x) using periodic cubic CMAP and minimum-image distances."""
    x,box = np.asarray(x,float),np.asarray(box,float)
    inverse = np.linalg.inv(box)
    def delta(i,j):
        u = (x[i]-x[j])@inverse
        return (u-np.rint(u))@box
    def angle(ids):
        a,b,c,d = ids.T
        axis = delta(c,b)
        axis /= np.linalg.norm(axis,axis=1,keepdims=True)
        u,v = np.cross(axis,delta(a,b)),np.cross(axis,delta(d,c))
        return np.arctan2((np.cross(u,v)*axis).sum(1),(u*v).sum(1))
    vector = np.zeros(WIDTH)
    cm,chi,pairs = blocks(vector)
    rows = terms(spec,'cmap')
    if len(rows):
        left = cardinal()(angle(rows[:,1:5]))
        right = cardinal()(angle(rows[:,5:]))
        np.add.at(cm,rows[:,0],right[:,:,None]*left[:,None,:])
    rows = terms(spec,'chi')
    if len(rows):
        phase = angle(rows[:,1:])[:,None]*np.arange(1,7)
        np.add.at(chi,rows[:,0],np.stack([np.cos(phase),np.sin(phase)],-1))
    rows = terms(spec,'nbfix')
    if len(rows):
        k,i,j = rows.T
        r6 = np.linalg.norm(delta(i,j),axis=1)**-6
        np.add.at(pairs,k,np.stack([r6*r6,-r6],1))
    require(np.isfinite(vector).all(),'Invalid geometric feature')
    return vector


def corrections(phi,spec):
    """Create additive OpenMM forces, preserving the base system and exclusions."""
    import openmm as mm
    cm,chi,pairs = blocks(phi)
    cmap = mm.CMAPTorsionForce()
    for grid in cm:
        cmap.addMap(24,(4.184*grid).ravel().tolist())
    for row in terms(spec,'cmap'):
        cmap.addTorsion(*row.tolist())
    names = [f'{f}{n}' for n in range(1,7) for f in ('a','b')]
    torsion = mm.CustomTorsionForce('+'.join(f'a{n}*cos({n}*theta)+b{n}*sin({n}*theta)' for n in range(1,7)))
    for name in names:
        torsion.addPerTorsionParameter(name)
    for row in terms(spec,'chi'):
        torsion.addTorsion(*row[1:].tolist(),(4.184*chi[row[0]]).ravel().tolist())
    pair = mm.CustomBondForce('c12/r^12-c6/r^6')
    for name in ('c12','c6'):
        pair.addPerBondParameter(name)
    for k,i,j in terms(spec,'nbfix').tolist():
        pair.addBond(i,j,(4.184*pairs[k]).tolist())
    for force in (cmap,torsion,pair):
        force.setUsesPeriodicBoundaryConditions(True)
    return cmap,torsion,pair


def export(phi,folder,spec):
    """OpenMM additive XML and GROMACS corrections in kJ/mol and nm."""
    import openmm as mm
    folder = Path(folder)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    cm,chi,pairs = blocks(phi)
    for label,force in zip(('cmap','chi','nbfix'),corrections(phi,spec)):
        (folder/(label+'.xml')).write_text(mm.XmlSerializer.serialize(force))
    with (folder/'cmap.itp').open('w') as f:
        print('[ cmaptypes ]',file=f)
        for grid,names in zip(cm,spec['cmap_types']):
            require(len(names)==5,'Five CMAP atom types')
            # GROMACS begins at -pi and runs the second dihedral fastest.
            values = 4.184*np.roll(grid.T,(12,12),axis=(0,1)).ravel()
            print(*names,1,24,24,*values,file=f)
    with (folder/'nbfix.itp').open('w') as f:
        print('[ nonbond_params ]',file=f)
        for (c12,c6),names in zip(pairs,spec['pair_types']):
            require(len(names)==2,'Two NBFIX atom types')
            print(*names,1,4.184*c6,4.184*c12,file=f)
    # Alternative explicit special-pair table. Both files use combination rule 1.
    with (folder/'pairtypes.itp').open('w') as f:
        print('[ pairtypes ]',file=f)
        for (c12,c6),names in zip(pairs,spec['pair_types']):
            print(*names,1,4.184*c6,4.184*c12,file=f)
    angle = np.arange(-180.,181.)
    n = np.arange(1,7)
    t = np.radians(angle[:,None])*n
    for i,terms_i in enumerate(chi):
        a,b = (4.184*terms_i).T
        energy = np.cos(t)@a+np.sin(t)@b
        torque = np.pi/180*(np.sin(t)@(n*a)-np.cos(t)@(n*b))
        np.savetxt(folder/f'table_d{i}.xvg',np.stack([angle,energy,torque],1),fmt='%.12g')


def load_spec(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    for key in ('system_xml','positions'):
        spec[key] = str((path.parent/spec[key]).resolve())
    require(len(spec['cmap_types'])==20 and len(spec['pair_types'])==40,'Force field type mapping')
    for k in ('cmap','chi','nbfix'):
        terms(spec,k)
    return spec


def simulate(phi,spec,T,P,seed,*,replicas=8,frames=2000,stride=2500,keep=0):
    """Run independent trajectories from a solvated, constrained HMR system."""
    import openmm as mm
    from openmm import unit
    system = mm.XmlSerializer.deserialize(Path(spec['system_xml']).read_text())
    xyz = np.load(spec['positions'],allow_pickle=False)
    require(xyz.shape==(system.getNumParticles(),3) and np.isfinite(xyz).all(),'Solvated positions in nm')
    require(system.getNumConstraints()>0 and system.usesPeriodicBoundaryConditions(),'Periodic constrained system required')
    require(not any('Barostat' in type(f).__name__ for f in system.getForces()),'Supply base system without barostat')
    nonbonded = [f for f in system.getForces() if isinstance(f,mm.NonbondedForce)]
    require(nonbonded and all(f.getNonbondedMethod()==f.PME and
            abs(f.getCutoffDistance().value_in_unit(unit.nanometer)-1.)<1e-6 for f in nonbonded),
            'PME and 1 nm real-space cutoff required')
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(xyz))]
    require(all(m==0 or m>=2.99 for m in masses),'Repartition hydrogen masses to 3 Da before simulation')
    for force in corrections(phi,spec):
        system.addForce(force)
    barostat = mm.MonteCarloBarostat(P*unit.bar,T*unit.kelvin)
    system.addForce(barostat)
    require(replicas>0 and frames>0 and stride>0,'Simulation budget')
    columns = np.asarray(spec['protein_atoms'],int)
    require(len(columns)>0 and columns.min()>=0 and columns.max()<len(xyz)
            and len(set(columns))==len(columns),'Protein atom map')
    total = replicas*frames
    take = set(np.linspace(0,total-1,keep,dtype=int)) if keep else set()
    coords,values = [],np.empty((total,WIDTH),np.float32)
    for r in range(replicas):
        key = (int(seed)+2*r)%2147483645+1
        barostat.setRandomNumberSeed(key)
        integrator = mm.LangevinMiddleIntegrator(T*unit.kelvin,1/unit.picosecond,4*unit.femtoseconds)
        integrator.setRandomNumberSeed(key+1)
        import os
        requested = spec.get('platform','CUDA' if 'LOCAL_RANK' in os.environ and
                             any(mm.Platform.getPlatform(j).getName()=='CUDA'
                                 for j in range(mm.Platform.getNumPlatforms())) else None)
        platform = [mm.Platform.getPlatformByName(requested)] if requested else []
        if requested=='CUDA' and 'LOCAL_RANK' in os.environ:
            platform.append({'DeviceIndex':os.environ['LOCAL_RANK']})
        ctx = mm.Context(system,integrator,*platform)
        ctx.setPositions(xyz*unit.nanometer)
        ctx.setVelocitiesToTemperature(T*unit.kelvin,key)
        for t in range(frames):
            integrator.step(stride)
            state = ctx.getState(getPositions=True,enforcePeriodicBox=True)
            x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            j = r*frames+t
            values[j] = features(x,box,spec)
            if j in take:
                coords.append(10*x[columns])
        del ctx,integrator
    return values,np.asarray(coords,np.float32)
