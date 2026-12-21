"""Shared paired-backbone and heavy-atom network. Coordinates in angstroms."""
from torch.utils.checkpoint import checkpoint
from .landscape import Fields as Thermodynamics
import math
import torch
from torch import nn
import torch.nn.functional as F

def count(module):
    return sum(p.numel() for p in module.parameters())

def linear(i,o):
    return nn.Linear(i,o,bias=False)

def norm(x):
    return F.layer_norm(x,(x.size(-1),))

class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale=nn.Parameter(torch.ones(32))
        self.net=nn.Sequential(linear(32,1024),nn.SiLU(),nn.Linear(1024,128))
    def forward(self,x,r):
        n,a,c,o=x.unbind(2)
        unit=lambda v:F.normalize(v,dim=-1)
        b,u,v=unit(n-a),unit(c-a),unit(o-c)
        prev=torch.cat([a[:,:1],a[:,:-1]],1)
        nxt=torch.cat([a[:,1:],a[:,-1:]],1)
        features=torch.stack([(b*u).sum(-1),(b*v).sum(-1),(u*v).sum(-1),
            (unit(prev-a)*unit(nxt-a)).sum(-1),
            (torch.cross(b,u,dim=-1)*unit(nxt-a)).sum(-1),
            (torch.cross(b,u,dim=-1)*unit(prev-a)).sum(-1),
            (r<8).float().mean(-1),torch.exp(-r/6).mean(-1)],-1)
        return self.net(torch.cat((features,r/10),-1)*self.scale)

class Graph(nn.Module):
    def __init__(self,d,h,k,bias):
        super().__init__()
        self.centres=nn.Parameter(torch.linspace(2.,22.,k))
        self.radial=nn.Parameter(torch.randn(k)*.12)
        self.net=nn.Sequential(linear(d*2,h),nn.SiLU(),nn.Linear(h,256,bias=bias))
    def forward(self,x,r,idx):
        a=torch.exp(-((r[...,None]-self.centres)/1.25)**2)@self.radial
        w=x.new_zeros(x.size(0),x.size(1),x.size(1)).scatter(-1,idx,(a-r/6).softmax(-1).to(x))
        return norm(self.net(torch.cat((x,w@x),-1)))

class Pool(nn.Module):
    def __init__(self,z=32):
        super().__init__()
        self.query=nn.Parameter(torch.randn(z,256))
        self.pos=nn.Parameter(torch.randn(z,5)*.25)
        self.kv=linear(256,512)
        self.out=linear(256,256)
        self.ff=nn.Sequential(linear(256,1045),nn.SiLU(),linear(1045,256))
    def forward(self,x):
        k,v=self.kv(x).chunk(2,-1)
        t=torch.linspace(-1,1,x.size(1),device=x.device,dtype=x.dtype)
        basis=torch.stack([torch.cos(i*math.pi*(t+1)/2) for i in range(1,6)])
        att=(self.query@k.transpose(1,2)/16+self.pos@basis).softmax(-1)
        u=self.out(att@v)
        return norm(u+self.ff(u))

class Readout(nn.Module):
    def __init__(self,z=32):
        super().__init__()
        self.proj=linear(256,262)
        self.weight=nn.Parameter(torch.randn(z,278)/278**.5)
        self.bias=nn.Parameter(torch.zeros(z))
        self.register_buffer('mu',torch.zeros(z,dtype=torch.float64))
        self.register_buffer('whitener',torch.eye(z,dtype=torch.float64))
    def forward(self,u):
        return (torch.cat([self.proj(u),u[:,:,:16]],-1)*self.weight).sum(-1)+self.bias

def inverse_root(c):
    scale=c.diag().mean().clamp_min(1e-15)
    val,Q=torch.linalg.eigh(.99*c+.01*scale*torch.eye(c.size(0),device=c.device,dtype=c.dtype))
    return (Q*val.clamp_min(1e-4*scale).rsqrt())@Q.T

class Encoder(nn.Module):
    def __init__(self,z=32):
        super().__init__()
        self.geometry=Geometry()
        self.graph1=Graph(128,2695 if z==32 else 32,80,False)
        self.graph2=Graph(256,2395 if z==32 else 32,192,True)
        self.pool=Pool(z)
        self.readout=Readout(z)
        assert z!=32 or [count(m) for m in self.children()]==[164000,1380000,1840000,740000,76000]
    def raw(self,x):
        ca=x[:,:,1].contiguous()
        r,i=torch.cdist(ca,ca,compute_mode='donot_use_mm_for_euclid_dist').topk(min(25,ca.size(1)),largest=False)
        r,i=r[:,:,1:],i[:,:,1:]
        features=self.geometry(x,F.pad(r,(0,24-r.size(-1))))
        h=self.graph1(features,r,i)
        return self.readout(self.pool(h+self.graph2(h,r,i)))
    def whiten(self,y):
        return (y.double()-self.readout.mu)@self.readout.whitener
    def forward(self,x,ca=None):
        if ca is not None:
            # Compatibility for a CA-only input without inventing missing bond vectors.
            return self.forward(ca[None,:,None].expand(-1,-1,4,-1))[0],None
        return self.whiten(self.raw(x)).float()
    @torch.no_grad()
    def fit_whitening(self,y):
        y=y.double()
        mu=y.mean(0)
        self.readout.mu.copy_(mu)
        self.readout.whitener.copy_(inverse_root((y-mu).T@(y-mu)/len(y)))

    calibrate=fit_whitening

def vamp2(z0,z1):
    x,y=[u.double()-u.double().mean(0) for u in (z0,z1)]
    n=len(x)
    k=inverse_root(x.T@x/n)@(x.T@y/n)@inverse_root(y.T@y/n)
    return k.square().sum()


class Attention(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.h=heads
        self.q,self.k,self.v,self.out=[linear(d,d) for _ in range(4)]
    def forward(self,x,context=None,bias=None):
        c=x if context is None else context
        def split(t):
            return t.unflatten(-1,(self.h,-1)).transpose(-2,-3)
        a=F.scaled_dot_product_attention(split(self.q(x)),split(self.k(c)),split(self.v(c)),attn_mask=bias)
        return self.out(a.transpose(-2,-3).flatten(-2))

class Transition(nn.Module):
    def __init__(self,d,k):
        super().__init__()
        self.up=linear(d,2*k)
        self.down=linear(k,d)
    def forward(self,x):
        u,v=self.up(x).chunk(2,-1)
        return self.down(F.silu(u)*v)

def mlp(d,h):
    return nn.Sequential(linear(d,h),nn.SiLU(),linear(h,d))

class Triangle(nn.Module):
    def __init__(self,p):
        super().__init__()
        self.mix=linear(p,3*p)
        self.out=linear(p,p)
    def forward(self,p):
        a,b,g=self.mix(norm(p)).chunk(3,-1)
        with torch.autocast('cuda',enabled=False):
            if a.dtype in (torch.bfloat16,torch.float16):
                a,b = a.float(),b.float()
            product = torch.einsum('bikc,bjkc->bijc',a,b)/math.sqrt(p.size(2))
        return self.out(g.sigmoid()*product.to(g))

class PairBlock(nn.Module):
    def __init__(self,s,p):
        super().__init__()
        self.outgoing,self.incoming=Triangle(p),Triangle(p)
        self.start,self.end=Attention(p,4),Attention(p,4)
        self.single=Attention(s,16)
        self.bias=linear(p,16)
        self.ff=Transition(s,4*s)
        self.pff=Transition(p,4*p)
        self.dropout=nn.Dropout(.10)
    def forward(self,e,p):
        p=p+self.outgoing(p)
        p=p+self.incoming(p.transpose(1,2)).transpose(1,2)
        p=p+self.start(norm(p))
        p=p+self.end(norm(p.transpose(1,2))).transpose(1,2)
        e=e+self.single(norm(e),bias=self.bias(norm(p)).movedim(-1,1).contiguous())
        return e+self.dropout(self.ff(norm(e))),p+self.dropout(self.pff(norm(p)))

class Trunk(nn.Module):
    def __init__(self,s=256,p=128,blocks=48):
        super().__init__()
        self.token=nn.Embedding(32,s)
        self.rel=nn.Embedding(64,p)
        self.msa=nn.ModuleList(nn.ModuleList([Attention(s,8),Attention(s,8),Transition(s,4*s)])
                               for _ in range(38 if blocks==48 else 1))
        self.project=mlp(s,4806 if s==256 else 64)
        self.sides=linear(s,2*p)
        self.blocks=nn.ModuleList(PairBlock(s,p) for _ in range(blocks))

    @property
    def embed(self):
        return self.token

    @staticmethod
    def axial(m,layers):
        row,col,ff=layers
        m=m+row(norm(m))
        m=m+col(norm(m.transpose(1,2))).transpose(1,2)
        return m+ff(norm(m))

    def forward(self,msa,alignment=None):
        if alignment is not None:
            e,p=self.forward(alignment[None])
            return e[0],p[0]
        recompute=self.training and len(self.blocks)>1 and torch.is_grad_enabled()
        m=self.token(msa)
        for layers in self.msa:
            m=checkpoint(self.axial,m,layers,use_reentrant=False) if recompute else self.axial(m,layers)
        e=norm(m[:,0]+self.project(norm(m.mean(1))))
        a,b=self.sides(e).chunk(2,-1)
        i=torch.arange(e.size(1),device=e.device)
        p=a[:,:,None]+b[:,None,:]+self.rel((i[:,None]-i[None,:]+32).clamp(0,63))
        for block in self.blocks:
            e,p=checkpoint(block,e,p,use_reentrant=False) if recompute else block(e,p)
        return norm(e),norm(p)

class Fields(nn.Module):
    def __init__(self,s=256,z=32):
        super().__init__()
        d=192 if s==256 else 24
        self.start=linear(s+z,d)
        self.blocks=nn.ModuleList(nn.Sequential(linear(d,d),nn.SiLU(),mlp(d,4*d)) for _ in range(3))
        self.site=linear(64,d)
        self.coupling=nn.ModuleList(nn.ModuleList([Attention(d,6),Attention(d,6)]) for _ in range(12 if s==256 else 1))
        self.gate=mlp(d,513 if s==256 else 32)
        self.scalars=linear(d,5)
        # Entropy and heat capacity use kcal/mol/K. Start close to a flat prior.
        with torch.no_grad():
            self.scalars.weight.mul_(torch.tensor([.1,.0002,.001,.1,1.])[:,None])
        self.pka=linear(d,1)

    def forward(self,z,e,sites):
        single=e.ndim==2
        if single:
            site=e[sites,:64]
            sites=F.pad(site,(0,64-site.size(-1))).expand(len(z),-1,-1)
            e=e[None].expand(len(z),-1,-1)
        h=self.start(torch.cat((z,e.mean(1)),dim=-1))
        for block in self.blocks:
            h=h+block(norm(h))
        s=self.site(sites)
        for local,cross in (self.coupling if s.size(1) else ()):
            s=s+local(norm(s))
            s=s+cross(norm(s),norm(torch.cat([s,h[:,None]],1)))
        context=self.gate(norm(s.mean(1))) if s.size(1) else 0
        vals=self.scalars(norm(h+context)).float()
        pka=self.pka(norm(s)).squeeze(-1).float()
        if single:
            H,S,Cp,m,V=vals.unbind(-1)
            return Thermodynamics(H,S,Cp,pka,m,V)
        return dict(zip(['H0','S0','Cp','m','dV'],vals.unbind(-1)),pKa=pka)

class FlowBlock(nn.Module):
    def __init__(self,s,z):
        super().__init__()
        self.attn=Attention(s,8)
        self.ff=Transition(s,2*s)
        self.invariant=linear(64,s)
        self.gate=linear(s,64)
        self.ada=linear(s+z,2*s)
    def forward(self,h,v,cond,bias):
        scale,shift=self.ada(cond).chunk(2,-1)
        h=h+self.invariant(v.square().sum(-2))
        h=h+self.attn(norm(h)*(1+scale)+shift,bias=bias)
        h=h+self.ff(norm(h))
        v=v*(1+.1*self.gate(norm(h)).tanh().unsqueeze(-2))
        return h,v

class Decoder(nn.Module):
    def __init__(self,s=256,z=32,depth=12):
        super().__init__()
        self.time=mlp(s,4244 if s==256 else 64)
        self.blocks=nn.ModuleList(FlowBlock(s,z) for _ in range(depth))
        self.out=linear(64,1)
        self.dropout=nn.Dropout(.05)

    def forward(self,x,t,z,e,p,residue=None,pair=None,*,flow_training=False):
        # The supervised CFM pass uses dropout. Euler integration and adjoint replay share a deterministic drift.
        if flow_training:
            e=self.dropout(e)
        if residue is not None:
            # Shared residue attention, atom-specific vector channels in the same basis.
            types=p
            first=torch.searchsorted(residue,torch.arange(len(e),device=x.device))
            indices=(first[:,None]+torch.arange(4,device=x.device)).minimum(
                torch.cat([first[1:],first.new_tensor([len(x)])])[:,None]-1)
            if pair is None:
                pair=e.new_zeros(len(e),len(e),8)
            vectors=x[indices]
            h,v=self.features(vectors[None],x.new_tensor([t]),z[None],e[None],pair[None])
            local=x-x.mean(0)
            basis=v[0,residue]
            atom_id=(types[:,None]+1)*torch.arange(1,65,device=x.device)/64
            gate=self.blocks[-1].gate(norm(h[0]))[residue].tanh()
            atom=local[:,:,None]*(1+gate*atom_id.sin())[:,None]/10
            vel=self.out(basis+atom).squeeze(-1)+.01*local
            return vel-vel.mean(0)
        h,v=self.features(x,t,z,e,p)
        xyz=x-x.mean((1,2),keepdim=True)
        vel=self.out(v).squeeze(-1)[:,:,None]+.01*xyz
        return vel-vel.mean((1,2),keepdim=True)

    def features(self,x,t,z,e,p):
        f=torch.arange(1,e.size(-1)//2+1,device=x.device,dtype=x.dtype)*math.pi
        phase=t[:,None]*f
        h=e+self.time(torch.cat([phase.cos(),phase.sin()],1))[:,None]
        c=torch.cat([z[:,None].expand(-1,e.size(1),-1),e],dim=-1)
        xyz=x-x.mean((1,2),keepdim=True)
        v=xyz.transpose(2,3).repeat(1,1,1,16)/10
        bias=p.unflatten(-1,(8,-1)).mean(-1).movedim(-1,1).contiguous()
        for layer in self.blocks:
            h,v=layer(h,v,c,bias)
        return h,v

    steps = 32

    @staticmethod
    def project(x,bonds,lengths,strength):
        i,j = bonds
        d = x[j]-x[i]
        correction = .5*strength*d*(1-lengths[:,None]/d.norm(dim=1,keepdim=True).clamp_min(1e-8))
        return x.index_add(0,i,correction).index_add(0,j,-correction)

    def sample(self,x,z,s,atom_types,residue,bonds,lengths,strength,pair=None,*,path=None):
        x = x-x.mean(0)
        for step in range(self.steps):
            if path is not None:
                path.append(x.detach())
            v = self(x,step/self.steps,z,s,atom_types,residue,pair)
            x = self.project(x+v/self.steps,bonds,lengths,strength)
        return x-x.mean(0)


class Diffusion(nn.Module):
    def __init__(self,s=256,z=32):
        super().__init__()
        self.width=s
        d=128 if s==256 else 32
        self.start=nn.Linear(s+z,d)
        self.ff=nn.ModuleList(Transition(d,2*d) for _ in range(2))
        self.groups=nn.ModuleList(mlp(d,3612 if s==256 else 64) for _ in range(4))
        self.gain=nn.Parameter(torch.ones(d))
        self.out=linear(d,z*(z+1)//2)

    def forward(self,z,T,T0=None,eta=None,eta0=None,pooled=None):
        if T0 is not None:
            context=z.new_zeros(self.width) if pooled is None else pooled
            return self.forward(z,context.expand(len(z),1,-1))*(T/T0)*(eta0/eta)
        tri=self.out(self.features(z,T)).float()
        width=z.size(-1)
        L=tri.new_zeros(len(z),width,width)
        i,j=torch.tril_indices(width,width,device=tri.device)
        L[:,i,j]=torch.where(i==j,F.softplus(tri)+1e-3,.05*tri)
        return L@L.transpose(1,2)+1e-6*torch.eye(width,device=tri.device,dtype=tri.dtype)

    def features(self,z,e):
        h=self.start(torch.cat([z,e.mean(1)],-1))
        for layer in self.ff:
            h=h+layer(norm(h))
        h=h+.5*sum(layer(norm(h)) for layer in self.groups)
        return norm(h)*self.gain


class Antaeus(nn.Module):
    def __init__(self,s=256,p=128,z=32,blocks=48,depth=12):
        super().__init__()
        self.trunk=Trunk(s,p,blocks)
        self.encoder=Encoder(z)
        self.fields=Fields(s,z)
        self.decoder=Decoder(s,z,depth)
        self.diffusion=Diffusion(s,z)
        if (s,p,z,blocks,depth)==(256,128,32,48,12) and count(self)!=150000000:
            raise RuntimeError('Invalid parameter layout')

    def forward(self,x,msa,sites,t):
        e,p=self.trunk(msa)
        z=self.encoder(x)
        return z,self.fields(z,e,sites),self.decoder(x,t,z,e,p),self.diffusion(z,e)
