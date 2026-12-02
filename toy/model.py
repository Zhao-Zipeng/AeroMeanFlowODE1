"""Two-dimensional mechanism experiment; not the full UAV policy.

MFI is a dimension-reduced port of loss/meanflow_loss.py. No critic, teacher,
entropy bonus, 15-direction lattice, perception backbone or physical decoder.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from torch import nn


@dataclass
class Config:
    width: int = 64
    time_dim: int = 16
    batch: int = 128
    k: int = 8
    lr: float = 0.0003
    warmup_steps: int = 6000
    adaptation_steps: int = 4000
    eval_every: int = 200
    eval_samples: int = 4096
    time_steps: int = 50
    lambda_mf: float = 0.5
    adaptive_power: float = 0.2
    epsilon: float = 1e-4
    target_std: float = 0.10
    valid_radius: float = 0.18
    coverage_mass: float = 0.02
    cost_temperature: float = 0.035
    selection_temperature: float = 0.2
    centers: tuple = ((-0.60, -0.40), (0.60, -0.40), (0.0, 0.65))
    # Two pre-specified task landscapes: no preferred mode; then mild preference.
    scenarios: tuple = ('equal', 'unequal')

    def dict(self):
        return asdict(self)


class Policy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        freq = torch.exp(torch.arange(cfg.time_dim // 2) * (-math.log(10000) / (cfg.time_dim // 2 - 1)))
        self.register_buffer('frequency', freq)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_dim,cfg.time_dim),nn.SiLU(),nn.Linear(cfg.time_dim,cfg.time_dim))
        self.trunk = nn.Sequential(nn.Linear(2+cfg.time_dim,cfg.width),nn.SiLU(),
                                   nn.Linear(cfg.width,cfg.width),nn.SiLU(),
                                   nn.Linear(cfg.width,cfg.width),nn.SiLU())
        self.output = nn.Linear(cfg.width,2)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, z, t):
        t = torch.as_tensor(t,dtype=z.dtype,device=z.device)
        t = torch.broadcast_to(t,(*z.shape[:-1],1))
        phase = t*self.frequency
        emb = self.time_mlp(torch.cat((phase.sin(),phase.cos()),-1))
        return self.output(self.trunk(torch.cat((z,emb),-1)))

    def sample(self, noise):
        # Exactly one network evaluation, no ODE solver / denoising loop.
        return self(noise,1.)


def targets(cfg,n,generator):
    ids=torch.randint(0,3,(n,),generator=generator)
    return torch.tensor(cfg.centers,dtype=torch.float32)[ids]+cfg.target_std*torch.randn(n,2,generator=generator)


def mfi_loss(policy,target,noise,t,cfg):
    z=(1-t)*target+t*noise
    velocity=noise-target
    prediction,derivative=torch.func.jvp(lambda x,time:policy(x,time),(z,t),(velocity,torch.ones_like(t)))
    regression_target=(z+(t-1)*velocity-t*derivative).detach().clamp(-5.,5.)
    mse=(prediction-regression_target).square().mean(-1)
    weights=(mse.detach()+cfg.epsilon).pow(-cfg.adaptive_power)
    return (weights*mse).mean()


def cost(actions,cfg,scenario):
    centers=actions.new_tensor(cfg.centers)
    d2=(actions.unsqueeze(-2)-centers).square().sum(-1)
    offsets=actions.new_tensor([0.,0.,0.] if scenario=='equal' else [0.,0.03,0.06])
    tau=cfg.cost_temperature
    # Shift by tau log 3 for a nonnegative smooth soft minimum. All three wells
    # remain valid; unequal explicitly favours the first, unlike equal.
    return -tau*torch.logsumexp(-(d2+offsets)/tau,-1)+tau*math.log(3.)


def task_loss(actions,cfg,scenario):
    values=cost(actions,cfg,scenario)
    weights=torch.softmax(-values/cfg.selection_temperature,-1).detach()
    # Same detached-softmin aggregation principle as the project's trajectory loss.
    return (weights*values).sum(-1).mean()


def metrics(samples,cfg,scenario,reference=None):
    a=np.asarray(samples,dtype=np.float64).reshape(-1,2)
    d2=((a[:,None,:]-np.array(cfg.centers)[None,:,:])**2).sum(-1)
    ids=d2.argmin(-1);dist=np.sqrt(d2.min(-1));valid=dist<=cfg.valid_radius
    fractions=np.bincount(ids[valid],minlength=3)/len(a)
    grouped=valid.reshape(-1,cfg.k)
    task=cost(torch.tensor(a,dtype=torch.float64),cfg,scenario).numpy()
    result={'valid_fraction':float(valid.mean()),'mode_coverage':int((fractions>=cfg.coverage_mass).sum()),
            'nearest_mode_distance':float(dist.mean()),'mean_cost':float(task.mean()),
            'oracle_cost_k':float(task.reshape(-1,cfg.k).min(-1).mean()),
            'any_valid_k':float(grouped.any(-1).mean()),
            'oracle_selected_valid':float(grouped[np.arange(len(grouped)),task.reshape(-1,cfg.k).argmin(-1)].mean()),
            'outside_view_fraction':float((np.abs(a)>1.2).any(-1).mean()),
            'mode_tv':float(.5*(np.abs(fractions-1/3).sum()+1-valid.mean()))}
    result.update({f'mode_{i}_mass':float(f)for i,f in enumerate(fractions)})
    if reference is not None:
        angles=np.arange(32)*np.pi/32
        directions=np.stack([np.cos(angles),np.sin(angles)])
        # Fixed, deterministic projection directions; fresh held-out target samples.
        result['sliced_w1']=float(np.abs(np.sort(a@directions,axis=0)-np.sort(np.asarray(reference)@directions,axis=0)).mean())
    return result
