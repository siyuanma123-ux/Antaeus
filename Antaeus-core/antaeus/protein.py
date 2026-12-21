"""Single-chain heavy-atom topologies for coordinate and sequence input."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .cohorts import require

AA = 'ARNDCQEGHILKMFPSTWYV'
THREE = 'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()
SHORT = dict(zip(THREE, AA))
# Each path lists consecutive bonds. Repeated nodes close rings.
SIDE = dict(zip(AA, (
    'CB','CB CG CD NE CZ NH1,CZ NH2','CB CG OD1,CG ND2','CB CG OD1,CG OD2',
    'CB SG','CB CG CD OE1,CD NE2','CB CG CD OE1,CD OE2','',
    'CB CG ND1 CE1 NE2 CD2 CG','CB CG1 CD1,CB CG2','CB CG CD1,CG CD2',
    'CB CG CD CE NZ','CB CG SD CE','CB CG CD1 CE1 CZ CE2 CD2 CG','CB CG CD N',
    'CB OG','CB OG1,CB CG2','CB CG CD1 NE1 CE2 CD2 CG,CE2 CZ2 CH2 CZ3 CE3 CD2',
    'CB CG CD1 CE1 CZ CE2 CD2 CG,CZ OH','CB CG1,CB CG2')))
NAMES = sorted(set('N CA C O OXT'.split()+(' '.join(SIDE.values())).replace(',',' ').split()))


def encode(sequence):
    require(len(sequence)>1 and set(sequence)<=set(AA),'Expected standard amino acids')
    return torch.tensor([AA.index(a) for a in sequence])


def fasta(path):
    rows = [r.strip() for r in Path(path).read_text().splitlines() if r.strip()]
    require(rows and rows[0].startswith('>') and sum(r.startswith('>') for r in rows)==1,
            'Expected a single FASTA record')
    return ''.join(rows[1:]).upper()


def topology(sequence):
    atoms,edges,lengths = [],[],[]
    previous = None
    for i,aa in enumerate(sequence):
        idx = {}
        for path in ['N CA C O']+(['CA '+SIDE[aa]] if SIDE[aa] else []):
            for branch in path.split(','):
                last = None
                for name in branch.split():
                    if name not in idx:
                        idx[name] = len(atoms)
                        atoms.append((i,name))
                    if last:
                        edges.append((idx[last],idx[name]))
                        elements = ''.join(sorted((last[0],name[0])))
                        length = {'CN':1.46,'CO':1.42,'CS':1.81}.get(elements,1.53)
                        if last=='C' and name=='O':
                            length = 1.23
                        elif aa in 'YFWH' and last not in ('CA','CB') and name!='OH':
                            length = 1.39
                        lengths.append(length)
                    last = name
        if previous is not None:
            edges.append((previous,idx['N']))
            lengths.append(1.33)
        previous = idx['C']
    return atoms,torch.tensor(edges).T.contiguous(),torch.tensor(lengths)


@dataclass
class Protein:
    sequence: str
    xyz: torch.Tensor = None
    msa: torch.Tensor = None

    def __post_init__(self):
        self.tokens = encode(self.sequence)
        self.atoms,self.edges,self.lengths = topology(self.sequence)
        self.ca = torch.tensor([i for i,(_,a) in enumerate(self.atoms) if a=='CA'])
        self.residue = torch.tensor([i for i,_ in self.atoms])
        self.types = torch.tensor([NAMES.index(a) for _,a in self.atoms])
        self.sha = sha256(self.sequence.encode('ascii')).hexdigest()
        if self.msa is None:
            self.msa = self.tokens[None]
        require(self.msa.ndim==2 and len(self.msa)<=512 and torch.equal(self.msa[0],self.tokens)
                and self.msa.min()>=0 and self.msa.max()<24,'Invalid MSA or query')
        if self.xyz is not None:
            require(self.xyz.ndim==3 and len(self.xyz)>0 and self.xyz.shape[1:]==(len(self.atoms),3)
                    and torch.isfinite(self.xyz).all(),'Coordinate shape or values')
            self.xyz = self.xyz.float()-self.xyz.float().mean(1,keepdim=True)

    def to(self,device):
        for k,v in vars(self).items():
            if isinstance(v,torch.Tensor):
                setattr(self,k,v.to(device))
        return self

    def representations(self,model):
        s,self.pair = model.trunk(self.tokens,self.msa)
        return s

    def latent(self,model,s,frames):
        return model.encoder(self.backbone(frames))

    def backbone(self,frames):
        return frames[:,self.ca[:,None]+self.ca.new_tensor([-1,0,1,2])]

    def write(self,path,frames):
        with Path(path).open('x') as f:
            for m,x in enumerate(frames,1):
                require(len(x)==len(self.atoms) and torch.isfinite(x).all(),'Invalid output structure')
                f.write(f'MODEL     {m:4d}\n')
                for j,((i,a),(u,v,w)) in enumerate(zip(self.atoms,x.detach().cpu().tolist()),1):
                    res = THREE[AA.index(self.sequence[i])]
                    f.write(f'ATOM  {j:5d} {(" "+a):4s} {res} A{i+1:4d}    {u:8.3f}{v:8.3f}{w:8.3f}  1.00  0.00          {a[0]:>2}\n')
                f.write('ENDMDL\n')
            f.write('END\n')


def from_frames(frames):
    require(len(frames)>0,'No ATOM records')
    keys = list(frames[0])
    sequence = ''.join(SHORT[k[-1]] for k in keys)
    atoms,_,_ = topology(sequence)
    xyz = []
    for frame in frames:
        require(list(frame)==keys,'Inconsistent model residues')
        missing = [(keys[i],a) for i,a in atoms if a not in frame[keys[i]]]
        require(not missing,f'Missing heavy atoms {missing[:3]}')
        xyz.append([frame[keys[i]][a] for i,a in atoms])
    return Protein(sequence,torch.tensor(np.asarray(xyz),dtype=torch.float32))


def read_protein(path,chain=None):
    path = Path(path)
    if path.suffix.lower() in ('.fa','.fasta','.faa'):
        return Protein(fasta(path))
    frames,frame = [],{}
    for line in path.read_text().splitlines():
        if line.startswith('ENDMDL') and frame:
            frames.append(frame)
            frame = {}
        if not line.startswith('ATOM  ') or line[16] not in ' A':
            continue
        if chain is None:
            chain = line[21]
        if line[21]!=chain:
            continue
        key = (chain,line[22:27],line[17:20].strip())
        require(key[-1] in SHORT,'Unsupported residue '+key[-1])
        name = line[12:16].strip()
        if name in NAMES:
            frame.setdefault(key,{})[name] = tuple(float(line[i:i+8]) for i in (30,38,46))
    if frame:
        frames.append(frame)
    return from_frames(frames)
