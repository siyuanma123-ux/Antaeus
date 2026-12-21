"""torchrun data parallelism with partitioned gradients and AdamW state."""
import os
import torch
import torch.distributed as dist
from .cohorts import require


def initialize(device):
    size = int(os.environ.get('WORLD_SIZE','1'))
    if size>1 and not dist.is_initialized():
        if device=='cuda':
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        # Physical simulations between collectives can outlast the default timeout.
        from datetime import timedelta
        dist.init_process_group('nccl' if device=='cuda' else 'gloo',
                                timeout=timedelta(hours=float(os.getenv('ANTAEUS_TIMEOUT_HOURS','24'))))
    return (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)


def gather_pairs(x,indices,total):
    """Gather disjoint rows. The identical global loss on each rank tracks local rows only."""
    y = x.new_zeros(total,x.shape[-1])
    if dist.is_initialized():
        with torch.no_grad():
            y.index_copy_(0,indices,x.detach())
            dist.all_reduce(y)
    return y.index_copy(0,indices,x)


class Shards:
    """Place each tensor and its moments on one optimizer rank, keeping model replicas."""
    def __init__(self,params):
        self.rank,self.size = (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)
        self.params = params
        self.device = params[0].device
        self.bins = [[] for _ in range(self.size)]
        loads = [0]*self.size
        for i in sorted(range(len(params)),key=lambda i:-params[i].numel()):
            owner = min(range(self.size),key=loads.__getitem__)
            self.bins[owner].append(i)
            loads[owner] += params[i].numel()
        self.local = [params[i] for i in self.bins[self.rank]]

    @torch.no_grad()
    def reduce_clip(self):
        if self.size==1:
            return torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        used = torch.tensor([p.grad is not None for p in self.params],device=self.device,dtype=torch.int32)
        dist.all_reduce(used,op=dist.ReduceOp.MAX)
        self.used = used.tolist()
        for rank,indices in enumerate(self.bins):
            selected = [self.params[i] for i in indices if self.used[i]]
            if not selected:
                continue
            buf = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                             for p in selected])
            dist.reduce(buf,dst=rank)
            for p,g in zip(selected,buf.split([p.numel() for p in selected])):
                p.grad = g.view_as(p) if rank==self.rank else None
        norm2 = torch.zeros((),device=self.device)
        for p in self.local:
            if p.grad is not None:
                norm2.add_(p.grad.square().sum())
        dist.all_reduce(norm2)
        require(torch.isfinite(norm2),'Invalid global gradient')
        scale = (1/(norm2.sqrt()+1e-6)).clamp_max(1.)
        for p in self.local:
            if p.grad is not None:
                p.grad.mul_(scale)

    @torch.no_grad()
    def synchronize(self):
        if self.size==1:
            return
        for owner,indices in enumerate(self.bins):
            ps = [self.params[i] for i in indices if self.used[i]]
            if ps:
                updated = torch.cat([p.flatten() for p in ps])
                dist.broadcast(updated,src=owner)
                if owner!=self.rank:
                    for p,v in zip(ps,updated.split([p.numel() for p in ps])):
                        p.copy_(v.view_as(p))


def reduce_array(a,minimum=False):
    """Sum host-side Hessian blocks without staging a second dense matrix on the GPU."""
    if not dist.is_initialized() or dist.get_world_size()==1:
        return a
    device = 'cuda' if dist.get_backend()=='nccl' else 'cpu'
    op = dist.ReduceOp.MIN if minimum else dist.ReduceOp.SUM
    for chunk in torch.from_numpy(a).reshape(-1).split(1048576):
        buf = chunk.to(device)
        dist.all_reduce(buf,op=op)
        if buf.is_cuda:
            chunk.copy_(buf)
    return a
