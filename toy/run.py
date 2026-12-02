"""CPU-reproducible one-step policy toy; only writes beneath this directory."""
import argparse,copy,csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import torch
from model import Config,Policy,targets,mfi_loss,task_loss,metrics

HERE=Path(__file__).resolve().parent
METHODS=('distribution','task','joint')

def digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def write_csv(path,rows):
    if not rows:return
    keys=sorted(set().union(*(r.keys()for r in rows)))
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def rng(seed):return torch.Generator().manual_seed(seed)

def run_seed(seed,cfg,out):
    started=time.monotonic();torch.manual_seed(seed)
    policy=Policy(cfg)
    initial=copy.deepcopy(policy.state_dict())
    ref=targets(cfg,cfg.eval_samples,rng(90000+seed)).numpy()
    eval_noise=torch.randn(cfg.eval_samples//cfg.k,cfg.k,2,generator=rng(80000+seed))
    rows=[];snapshots={};states={}
    snapshot_steps={0,cfg.adaptation_steps//4,cfg.adaptation_steps//2,cfg.adaptation_steps}
    warm_snapshots={0,cfg.warmup_steps//4,cfg.warmup_steps//2,cfg.warmup_steps}
    def evaluate(model,phase,method,scenario,step,store):
        model.eval()
        with torch.no_grad():samples=model.sample(eval_noise).numpy()
        m=metrics(samples,cfg,scenario,ref)
        rows.append(dict(seed=seed,phase=phase,method=method,scenario=scenario,step=step,**m))
        if store:
            snapshots[f'{phase}__{scenario}__{method}__{step}']=samples
            states[f'{phase}__{scenario}__{method}__{step}']=copy.deepcopy(model.state_dict())
        model.train()
        print(f'seed={seed} {phase}/{scenario}/{method} step={step} coverage={m["mode_coverage"]}/3 valid={m["valid_fraction"]:.3f} J={m["mean_cost"]:.4f}',flush=True)

    def train(model,phase,method,scenario,steps,eval_steps):
        # Every continuation gets a fresh Adam optimizer with the same settings.
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr)
        # Independent RNGs ensure ablations see identical MFI draws and task noise,
        # even when the other loss is omitted. Evaluation never consumes these.
        source=rng(seed+1000 if phase=='warmup' else seed+2000)
        deployment=rng(seed+3000 if phase=='warmup' else seed+4000)
        evaluate(model,phase,method,scenario,0,True)
        for step in range(1,steps+1):
            optimizer.zero_grad(set_to_none=True)
            loss=torch.tensor(0.)
            if method!='task':
                a=targets(cfg,cfg.batch,source)
                e=torch.randn(cfg.batch,2,generator=source)
                t=torch.randint(1,cfg.time_steps+1,(cfg.batch,1),generator=source).float()/cfg.time_steps
                loss=loss+cfg.lambda_mf*mfi_loss(model,a,e,t,cfg)
            if method!='distribution':
                noise=torch.randn(cfg.batch,cfg.k,2,generator=deployment)
                loss=loss+task_loss(model.sample(noise),cfg,scenario)
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss: {seed}/{phase}/{method}/{step}')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()for p in model.parameters()):raise RuntimeError('nonfinite gradient')
            optimizer.step()
            if step%cfg.eval_every==0 or step==steps or step in eval_steps:
                evaluate(model,phase,method,scenario,step,step in eval_steps or step==steps)
        return optimizer

    train(policy,'warmup','distribution','equal',cfg.warmup_steps,warm_snapshots)
    common=copy.deepcopy(policy.state_dict());common_hash=digest(common)
    seed_dir=out/f'seed_{seed}';seed_dir.mkdir()
    torch.save({'config':cfg.dict(),'seed':seed,'state_dict':common,'policy_sha256':common_hash},seed_dir/'warmup.pt')
    for scenario in cfg.scenarios:
        for method in METHODS:
            model=Policy(cfg);model.load_state_dict(common)
            assert digest(model.state_dict())==common_hash
            train(model,'adaptation',method,scenario,cfg.adaptation_steps,snapshot_steps)
            torch.save({'config':cfg.dict(),'seed':seed,'scenario':scenario,'method':method,'state_dict':model.state_dict(),
                        'initial_policy_sha256':common_hash,'policy_sha256':digest(model.state_dict())},seed_dir/f'{scenario}_{method}.pt')
    # Retain every preset snapshot, including negative results; never pick best-looking epochs.
    np.savez_compressed(seed_dir/'samples.npz',reference=ref,noise=eval_noise.numpy(),**snapshots)
    torch.save(states,seed_dir/'snapshot_weights.pt')
    write_csv(seed_dir/'metrics.csv',rows)
    (seed_dir/'metadata.json').write_text(json.dumps({'seed':seed,'seconds':time.monotonic()-started,
        'common_initial_hash':common_hash,'zero_init_hash':digest(initial),'config':cfg.dict()},indent=2))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='results')
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--warmup-steps',type=int,default=6000)
    p.add_argument('--adaptation-steps',type=int,default=4000)
    p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--resume',action='store_true',help='Skip completed seeds with identical config; unfinished seeds need a fresh output directory.')
    args=p.parse_args()
    cfg=Config(warmup_steps=args.warmup_steps,adaptation_steps=args.adaptation_steps,eval_every=args.eval_every)
    if min(cfg.warmup_steps,cfg.adaptation_steps,cfg.eval_every)<1:p.error('step counts must be positive')
    if len(set(args.seeds))!=len(args.seeds):p.error('seeds must be distinct')
    out=(HERE/args.output).resolve()
    if not out.is_relative_to(HERE)or out==HERE:p.error('output must be a subdirectory of toy/')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    meta={'config':cfg.dict(),'seeds':args.seeds,'torch':torch.__version__,'numpy':np.__version__,
          'python':platform.python_version(),'device':'cpu','threads':args.threads,'status':'running',
          'source_sha256':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()for f in ['model.py','run.py']}}
    if out.exists():
        if not args.resume:p.error('output exists: use --resume or a new output path; no silent overwrite')
        old=json.loads((out/'experiment.json').read_text())
        for key in ['config','seeds','source_sha256']:
            if old[key]!=json.loads(json.dumps(meta[key])):p.error(f'resume mismatch: {key}')
    else:out.mkdir(parents=True)
    (out/'experiment.json').write_text(json.dumps(meta,indent=2))
    started=time.monotonic();all_rows=[]
    for seed in args.seeds:
        s=out/f'seed_{seed}'
        if args.resume and (s/'metadata.json').exists():
            with (s/'metrics.csv').open()as f:all_rows.extend(list(csv.DictReader(f)))
            continue
        if s.exists():raise RuntimeError(f'Incomplete seed directory retained: {s}; choose another output directory')
        all_rows.extend(run_seed(seed,cfg,out))
        write_csv(out/'metrics.csv',all_rows)
    meta.update(status='complete',seconds_this_invocation=time.monotonic()-started)
    (out/'experiment.json').write_text(json.dumps(meta,indent=2))
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
