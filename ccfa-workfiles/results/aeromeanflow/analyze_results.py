"""Read-only source audit. Run from the project root using the aero environment."""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
manifest, errors, mismatches = {}, [], []

def raw(path):
    b = path.read_bytes()
    manifest[str(path.relative_to(ROOT))] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    return b

def read(path):
    try:
        return json.loads(raw(path))
    except (OSError, ValueError) as e:
        errors.append(dict(path=str(path.relative_to(ROOT)), error=str(e)[:200]))
        return None

def wilson(k, n):
    z=1.959963984540054; p=k/n; c=1+z*z/n
    center=(p+z*z/(2*n))/c
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/c
    return [max(0,center-half),min(1,center+half)]

def num(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError): return None

def state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()

metrics = {'oi':'oi_m','jerk':'average_jerk_mps3','length':'trajectory_length_m',
           'speed':'average_speed_mps','pt':'planner_inference_ms_mean',
           'callback':'planner_callback_ms_mean','raw_oor':'planner_selected_raw_oor_ratio'}
runs=[]; offline={}; config_by_run={}; ckpt_cache={}
paths=sorted(ROOT.glob('outputs/AeroMeanFlow_*/best_forest_50*/summary.json'),key=lambda p:(int(p.parts[-3].split('_')[-1]),p.parts[-2]))
for path in paths:
    run=int(path.parts[-3].split('_')[-1])
    if not 3<=run<=25: continue
    directory=path.parent; label=f'_{run}'+('' if directory.name=='best_forest_50' else ':'+directory.name.removeprefix('best_forest_50'))
    summary=read(path)['scenes'][0]
    trials=list(csv.DictReader(raw(directory/'trials.csv').decode().splitlines()))
    identity=read(directory/'benchmark_identity.json'); effective=read(directory/'effective_config.json')
    snap=directory/'checkpoint_snapshot.pt'
    snap_bytes=raw(snap); filehash=hashlib.sha256(snap_bytes).hexdigest(); del snap_bytes
    if filehash not in ckpt_cache:
        ckpt=torch.load(snap,map_location='cpu',weights_only=False)
        ckpt_cache[filehash]=(state_hash(ckpt['policy']),ckpt['source'],ckpt['configuration'],ckpt['identity'])
    sh,source,checkpoint_cfg,trainidentity=ckpt_cache[filehash]
    cfg=read(ROOT/f'saved/AeroMeanFlow_{run}/configuration.json')
    for key,value in checkpoint_cfg.items():
        if key in cfg and cfg[key]!=value:mismatches.append([label,'checkpoint configuration',key,value,cfg[key]])
    config_by_run[run]=cfg
    eligible=[t for t in trials if t['status']!='preflight_unstable']
    n=len(eligible);k=sum(t['success']=='1' for t in eligible);a=sum(t['reached_goal']=='1' for t in eligible)
    r=dict(run=run,label=label,path=str(directory.relative_to(ROOT)),N=cfg['meanflow_time_steps'],lambda_mf=cfg['lambda_mf'],
           seed=cfg['seed'],total=len(trials),n=n,k=k,arrived=a,excluded=len(trials)-n,sr=k/n,arrival_rate=a/n,raw_sr=k/len(trials),ci=wilson(k,n),
           checkpoint=effective.get('checkpoint'),checkpoint_file_sha256=filehash,policy_sha256=sh,source=source,
           protocol=identity['config'],train_identity=trainidentity,
           protocol_sha256=hashlib.sha256(json.dumps(identity['config'],sort_keys=True).encode()).hexdigest(),
           status_counts={s:sum(t['status']==s for t in trials)for s in sorted(set(t['status']for t in trials))},metrics={})
    if filehash!=identity['checkpoint_sha256']:mismatches.append([label,'checkpoint hash'])
    for key,value in [('trials',len(trials)),('trials_excluding_preflight_unstable',n),('success_count_excluding_preflight_unstable',k),('reached_goal_count_excluding_preflight_unstable',a)]:
        if summary[key]!=value:mismatches.append([label,key,summary[key],value])
    for name,field in metrics.items():
        vals=[num(t.get(field))for t in trials];vals=[v for v in vals if v is not None]
        m=statistics.mean(vals)if vals else None;std=statistics.stdev(vals)if len(vals)>1 else None
        r['metrics'][name]=dict(n=len(vals),mean=m,std=std,values=vals)
        for stat,val in [('mean',m),('std',std)]:
            reported=summary.get(field+'_all_trials_'+stat)
            if val is not None and reported is not None and not math.isclose(val,reported,rel_tol=1e-8,abs_tol=1e-9):mismatches.append([label,field,stat,reported,val])
    ts=[num(t['time_to_success_s'])for t in trials if t['reached_goal']=='1'];ts=[x for x in ts if x is not None]
    r['metrics']['ts']=dict(n=len(ts),mean=statistics.mean(ts)if ts else None,std=statistics.stdev(ts)if len(ts)>1 else None,values=ts)
    r['trial_records']=[{key:t.get(key)for key in ['trial_id','planner_seed','status','success','reached_goal','collision_detected','metrics_valid',*metrics.values(),'time_to_success_s','planner_inference_ms_max','planner_callback_ms_max','planner_input_hold_ticks','postprocess_error']}for t in trials]
    runs.append(r)
    print(label,'N',r['N'],'lambda',r['lambda_mf'],'SR',f'{k}/{n}', 'state',sh[:10],flush=True)

for run in sorted(config_by_run):
    p=ROOT/f'saved/AeroMeanFlow_{run}'; o={}
    for name in ['configuration','parameters','run_summary','planning_metrics','flow_metrics','selection_metrics','cost_metrics','gradient_conflict_metrics','validation_loss_metrics']:
        d=read(p/(name+'.json'))
        if name in ['configuration','parameters','run_summary']:
            o[name]=d;continue
        if d is None:continue
        o[name+'_rows']=len(d)
        if name=='selection_metrics':
            o['selection_final']={k:v for k,v in d[-1].items()if k!='train'}
            o['selection_curve']=[dict(step=x['step'],J=x['val']['global']['selection']['J_selected_true']['mean'])for x in d]
        elif name=='flow_metrics':
            o['flow_final']=d[-1]['val'];o['flow_curve']=[dict(step=x['step'],diversity=x['val']['meanflow']['diversity_ratio'],raw_oor=x['val']['meanflow']['raw_out_of_range_ratio'])for x in d]
        elif name=='planning_metrics':o['planning_final']=d[-1]['val']
        elif name=='cost_metrics':o['cost_final']=d[-1]['val']
    offline[str(run)]=o

groups=defaultdict(list)
for r in runs:groups[r['policy_sha256']].append(r['label'])
payload=dict(runs=runs,offline=offline,configs=config_by_run,policy_groups=dict(groups),source_manifest=manifest,read_errors=errors,mismatches=mismatches)
(OUT/'cache/analysis.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
fields=['label','N','lambda_mf','seed','total','n','k','arrived','excluded','sr','raw_sr','arrival_rate','policy_sha256','checkpoint']
with (OUT/'closed_loop_summary.csv').open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=fields+[n+s for n in [*metrics,'ts']for s in ['_mean','_std']]);writer.writeheader()
    for r in runs:writer.writerow({**{k:r[k]for k in fields},**{n+s:r['metrics'][n][s[1:]]for n in [*metrics,'ts']for s in ['_mean','_std']}})
print('DONE',len(runs),'evaluations;',len(groups),'policy states;',len(set(r['protocol_sha256']for r in runs)),'protocols;',len(errors),'read errors;',len(mismatches),'mismatches')
