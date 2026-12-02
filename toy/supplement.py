"""Run cold-start controls and full-covariance Gaussian MLE under toy/."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import torch
from model import Config, targets, metrics
from run import run_seed, rng, write_csv

HERE = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='supplement_results')
    args=p.parse_args()
    out=(HERE/args.output).resolve()
    if not out.is_relative_to(HERE) or out==HERE:p.error('Output must be beneath toy/')
    if out.exists():p.error('Output already exists; choose a new directory')
    out.mkdir(parents=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    cfg=Config(warmup_steps=0,adaptation_steps=10000,eval_every=500)
    meta={'config':cfg.dict(),'seeds':[0,1,2],'status':'running','device':'cpu','threads':1,
          'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),
          'source_sha256':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ['model.py','run.py','supplement.py']}}
    (out/'experiment.json').write_text(json.dumps(meta,indent=2))
    start=time.monotonic();allrows=[];gaussian=[]
    for seed in meta['seeds']:
        # run_seed accepts zero warmup: evaluation only, no optimizer update.
        allrows.extend(run_seed(seed,cfg,out))
        write_csv(out/'metrics.csv',allrows)
        raw=np.load(out/f'seed_{seed}'/'samples.npz')
        train=targets(cfg,6000*cfg.batch,rng(70000+seed)).numpy().astype(np.float64)
        mean=train.mean(0);centered=train-mean;cov=centered.T@centered/len(train)
        samples=raw['noise'].astype(np.float64)@np.linalg.cholesky(cov).T+mean
        np.savez_compressed(out/f'seed_{seed}'/'gaussian.npz',mean=mean,covariance=cov,samples=samples)
        gaussian.append({'seed':seed,'method':'Gaussian MLE','train_samples':len(train),
                         **metrics(samples,cfg,'equal',raw['reference'])})
        write_csv(out/'gaussian_metrics.csv',gaussian)
    meta.update(status='complete',seconds_this_invocation=time.monotonic()-start)
    (out/'experiment.json').write_text(json.dumps(meta,indent=2))
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
