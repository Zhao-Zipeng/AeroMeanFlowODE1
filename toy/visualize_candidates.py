"""Decode real AeroMeanFlow candidates; all artifacts stay under toy/."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache/matplotlib'))
import numpy as np
import torch
from policy.aero_flow_network import AeroFlowNetwork
from policy.poly_solver import Poly5Solver
from config.config import cfg
from plot import plt,save,COLORS
from run import write_csv

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def trajectories(terminal,state,duration,times):
    """Return [B,P,K,T,3] in the common body frame with physical initial v/a."""
    result=np.empty((*terminal.shape[:-1],len(times),3))
    error=0.
    for b in range(len(terminal)):
        for p in range(terminal.shape[1]):
            for k in range(terminal.shape[2]):
                for d in range(3):
                    e=terminal[b,p,k]
                    poly=Poly5Solver(0.,state[b,d],state[b,3+d],e[d],e[3+d],e[6+d],duration)
                    result[b,p,k,:,d]=poly.get_position(times)
                    error=max(error,abs(poly.get_position(duration)-e[d]),
                              abs(poly.get_velocity(duration)-e[3+d]),abs(poly.get_acceleration(duration)-e[6+d]),
                              abs(poly.get_position(0)),abs(poly.get_velocity(0)-state[b,d]),
                              abs(poly.get_acceleration(0)-state[b,3+d]))
    if error>1e-8:raise AssertionError(f'Polynomial boundary mismatch: {error}')
    return result,error

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='candidate_results')
    p.add_argument('--rerun',action='store_true',help='Explicitly regenerate this diagnostic output, including figures.')
    args=p.parse_args();out=(HERE/args.output).resolve()
    if not out.is_relative_to(HERE)or out==HERE:p.error('Output must be beneath toy/')
    if out.exists()and not args.rerun:p.error('Output exists; choose a new directory or explicitly --rerun')
    out.mkdir(parents=True,exist_ok=args.rerun);figdir=out/'figures';figdir.mkdir(exist_ok=args.rerun)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    ckpt=ROOT/'outputs/AeroMeanFlow_21/best_forest_50/checkpoint_snapshot.pt'
    probe=ROOT/'outputs/meanflow_code_audit_20260919/probe_batch.pt'
    trainconfig=ROOT/'saved/AeroMeanFlow_21/configuration.json'
    training=json.loads(trainconfig.read_text())
    assert training['k_train']==training['k_eval']==8
    model=AeroFlowNetwork.from_checkpoint(ckpt,'cpu');batch=torch.load(probe,map_location='cpu',weights_only=False)
    assert model.method=='meanflow'
    B=len(batch['depth']);K=8;duration=float(cfg['sgm_time']);times=np.linspace(0,duration,61)
    state=batch['state'].numpy();rows=[];stored={};maxerror=0.;head_calls=[]
    with torch.no_grad():
        for seed in [0,1,2]:
            noise=torch.randn(B,15,K,9,generator=torch.Generator().manual_seed(seed))
            calls=[]
            hook=model.student_head.register_forward_hook(lambda *unused:calls.append(1))
            pred=model.inference(batch['depth'],batch['state'],num_samples=K,noise=noise)
            hook.remove();assert len(calls)==1;head_calls.append(len(calls))
            terminal=model.state_transform.pred_to_endstate_flow(pred['e'].clamp(-1,1)).numpy()
            traj,error=trajectories(terminal,state,duration,times);maxerror=max(maxerror,error)
            selected=pred['selected_index'].numpy();scores=pred['c'].numpy()
            np.testing.assert_array_equal(selected,scores.reshape(B,-1).argmin(1))
            np.testing.assert_allclose(terminal.reshape(B,-1,9)[np.arange(B),selected],pred['selected_terminal'].numpy(),atol=0,rtol=0)
            stored.update({f'seed{seed}_noise':noise.numpy(),f'seed{seed}_raw_e':pred['e'].numpy(),
                           f'seed{seed}_terminal':terminal,f'seed{seed}_trajectories':traj,
                           f'seed{seed}_scores':scores,f'seed{seed}_selected':selected})
            ii,jj=np.triu_indices(K,1)
            for b in range(B):
                for primitive in range(15):
                    endpoints=terminal[b,primitive,:,:3]
                    pair_distance=np.linalg.norm(endpoints[ii]-endpoints[jj],axis=-1)
                    delta=traj[b,primitive,ii]-traj[b,primitive,jj]
                    pair_path_rms=np.sqrt((delta**2).sum(-1).mean(-1))
                    within=np.mean(np.sum((endpoints-endpoints.mean(0))**2,axis=-1))
                    rows.append({'seed':seed,'observation':b,'sample_id':str(batch['sample_id'][b]),
                        'primitive':primitive,'selected_primitive':int(selected[b]//K),
                        'endpoint_pair_distance_m':float(pair_distance.mean()),
                        'endpoint_pairs_above_0.1m':float((pair_distance>.1).mean()),
                        'path_pair_rms_m':float(pair_path_rms.mean()),'within_endpoint_variance_m2':float(within),
                        'clamped_parameter_fraction':float((np.abs(pred['e'][b,primitive].numpy())>1).mean()),
                        'cached_target_count':int(batch['num_valid_targets'][b,primitive])})
    np.savez_compressed(out/'candidates.npz',times=times,state=state,depth=batch['depth'].numpy(),**stored)
    write_csv(out/'per_primitive.csv',rows)
    summary={}
    for key in ['endpoint_pair_distance_m','endpoint_pairs_above_0.1m','path_pair_rms_m','clamped_parameter_fraction']:
        values=np.array([r[key]for r in rows]);summary[key]={'mean':float(values.mean()),'median':float(np.median(values)),
            'p10':float(np.quantile(values,.1)),'p90':float(np.quantile(values,.9))}
    ratios=[];between=[];within=[]
    for seed in [0,1,2]:
        e=stored[f'seed{seed}_terminal'][...,:3];m=e.mean(2)
        w=((e-m[:,:,None])**2).sum(-1).mean((1,2));b=((m-m.mean(1,keepdims=True))**2).sum(-1).mean(1)
        within.extend(w);between.extend(b);ratios.extend(w/(w+b+1e-12))
    summary.update(within_variance_mean_m2=float(np.mean(within)),between_variance_mean_m2=float(np.mean(between)),
                   within_fraction_mean=float(np.mean(ratios)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    paths=stored['seed0_trajectories'];selected=stored['seed0_selected'];term=stored['seed0_terminal']
    cmap=plt.get_cmap('tab20');colors=[cmap(i)for i in range(15)]
    def draw(ax,obs,primitive=None):
        groups=range(15)if primitive is None else [primitive]
        for pr in groups:
            for k in range(K):
                xyz=paths[obs,pr,k];ax.plot(xyz[:,0],xyz[:,1],color=colors[pr],lw=.7,alpha=.42)
                ax.scatter(*xyz[-1,:2],s=5,color=colors[pr],alpha=.6)
        winner=paths[obs].reshape(15*K,len(times),3)[selected[obs]]
        if primitive is None or primitive==selected[obs]//K:
            ax.plot(winner[:,0],winner[:,1],color='#263644',lw=2,zorder=5)
            ax.scatter(*winner[-1,:2],marker='*',s=65,c='#263644',zorder=6)
        ax.scatter(0,0,s=25,c='#D2673D',zorder=7)
        ax.set(xlabel='Body x (m)',ylabel='Body y (m)',aspect='equal');ax.grid(alpha=.15)
    obs_ids=[0,10,20,30];fig,axes=plt.subplots(4,3,figsize=(13.8,14.4))
    for row,obs in enumerate(obs_ids):
        axes[row,0].imshow(batch['depth'][obs,0],cmap='cividis',vmin=0,vmax=1)
        axes[row,0].set_title(f'Observation {obs} · network depth input',fontsize=11);axes[row,0].axis('off')
        draw(axes[row,1],obs);axes[row,1].set_title('All directions: 15 × 8 candidates',fontsize=11)
        pr=int(selected[obs]//K);draw(axes[row,2],obs,pr)
        dist=next(r['endpoint_pair_distance_m']for r in rows if r['seed']==0 and r['observation']==obs and r['primitive']==pr)
        axes[row,2].set_title(f'Within selected direction {pr}: K=8\nMean endpoint separation {dist:.3f} m',fontsize=10)
    fig.suptitle('Real AeroMeanFlow: candidate diversity at a fixed observation',fontsize=17,x=.07,ha='left',y=.985)
    fig.text(.07,.014,'Existing checkpoint · noise seed 0 · Ktrain = Keval = 8 · one head forward per observation batch\n'
             'Dark curve/star: selected by learned cost. Colors: primitive directions. Body-frame XY projections; collision validity not evaluated.',fontsize=9)
    fig.subplots_adjust(top=.93,bottom=.07,left=.07,right=.97,wspace=.30,hspace=.42)
    save(fig,figdir,'01_real_candidates')
    fig,axes=plt.subplots(3,5,figsize=(15,8.8))
    for pr,ax in enumerate(axes.flat):
        draw(ax,0,pr);ax.set_title(f'Direction {pr}',fontsize=10);ax.tick_params(labelsize=8)
    fig.suptitle('Observation 0: noise-dependent candidates within every direction',x=.06,ha='left',fontsize=16)
    fig.text(.06,.013,'Every panel contains exactly K=8 generated trajectories, seed 0. Scales vary by direction; these panels show geometry, not safety.',fontsize=9)
    fig.subplots_adjust(top=.91,bottom=.09,left=.06,right=.98,wspace=.45,hspace=.48)
    save(fig,figdir,'02_within_all_directions')
    fig=plt.figure(figsize=(10,7));ax=fig.add_subplot(111,projection='3d')
    for pr in range(15):
        for k in range(K):
            xyz=paths[0,pr,k];ax.plot(*xyz.T,color=colors[pr],lw=.8,alpha=.55)
    winner=paths[0].reshape(120,len(times),3)[selected[0]];ax.plot(*winner.T,c='#263644',lw=2.5)
    ax.scatter(*winner[-1],marker='*',s=90,c='#263644');ax.scatter(0,0,0,c='#D2673D',s=40)
    ax.set(xlabel='Body x (m)',ylabel='Body y (m)',zlabel='Body z (m)');ax.view_init(elev=25,azim=-58)
    from matplotlib.ticker import MaxNLocator
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=9,pad=1)
    span=np.ptp(paths[0].reshape(-1,3),axis=0);ax.set_box_aspect(np.maximum(span,.1))
    fig.suptitle('Real decoded 3-D trajectories · observation 0',fontsize=17)
    fig.text(.07,.02,'15 directions × K=8 · real lattice + Poly5 decoding · learned-cost selection · no map collision test',fontsize=9)
    # Explicit margins: 3-D axis labels are not reliably included by tight bbox.
    fig.subplots_adjust(left=.03,right=.80,bottom=.17,top=.88)
    save(fig,figdir,'03_real_candidates_3d')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,label in zip(axes,['endpoint_pair_distance_m','path_pair_rms_m'],['Mean pairwise endpoint distance (m)','Mean pairwise trajectory RMS distance (m)']):
        ax.hist([r[key]for r in rows],bins=35,color=COLORS[0],alpha=.8);ax.set(xlabel=label,ylabel='Observation × seed × direction count')
        ax.axvline(summary[key]['median'],c=COLORS[1],ls='--',label=f'Median = {summary[key]["median"]:.3f} m');ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Within-direction variation across all cached observations',fontsize=15)
    fig.text(.06,.01,'40 observations × 3 noise seeds × 15 directions. Noise seeds are repeated draws, NOT independent model training runs.',fontsize=9)
    fig.subplots_adjust(bottom=.21,top=.84,wspace=.3);save(fig,figdir,'04_diversity_statistics')
    source_files=[ckpt,probe,trainconfig,HERE/'visualize_candidates.py',ROOT/'policy/state_transform.py',ROOT/'policy/poly_solver.py',ROOT/'policy/aero_flow_network.py']
    meta={'status':'complete','checkpoint':str(ckpt),'batch':str(probe),'k_train':8,'k_eval':8,
          'noise_seeds':[0,1,2],'observations':B,'display_observations':obs_ids,'display_noise_seed':0,
          'duration_s':duration,'head_calls_per_batch':head_calls,'max_polynomial_boundary_error':maxerror,
          'torch':torch.__version__,'source_sha256':{str(f.relative_to(ROOT)):sha(f)for f in source_files}}
    (out/'verification.json').write_text(json.dumps(meta,indent=2))
    report=f'''# 真实 AeroMeanFlow 候选可视化

使用现有 AeroMeanFlow_21 第 100 epoch 推理快照；读取现有 40 观测缓存。
训练配置 k_train=k_eval=8；本次每方向也固定 K=8，总共 15×8 条候选。
噪声种子 0/1/2 是同一个模型的重复抽样，不是三个独立训练模型。

![真实候选](figures/01_real_candidates.png)

## 已验证的内容

- 复用项目真实归一化参数限幅、lattice 解码、Poly5Solver；时长 {duration:.6f} s。
- 初末位置/速度/加速度边界最大数值误差 {maxerror:.3g}。
- 每次推理生成头只调用一次；学习评分 c 的最小值与部署选择结果逐项一致。
- 每张主图固定展示观测 0/10/20/30、噪声种子 0，没有根据离散程度选图。
- 所有 40×3×15 个方向的指标见 per_primitive.csv；原始参数、噪声、分数和轨迹见 candidates.npz。

## 数值结果与解释

- 同方向 8 条候选的平均两两终点距离：{summary['endpoint_pair_distance_m']['mean']:.4f} m；
  中位数 {summary['endpoint_pair_distance_m']['median']:.4f} m；
  10%–90% 分位 {summary['endpoint_pair_distance_m']['p10']:.4f}–{summary['endpoint_pair_distance_m']['p90']:.4f} m。
- 同方向两两轨迹 RMS 距离均值：{summary['path_pair_rms_m']['mean']:.4f} m。
- 两两终点距离超过 0.1 m 的比例均值：{100*summary['endpoint_pairs_above_0.1m']['mean']:.2f}%。
- 终点位置总方差中，同方向内方差占比的逐观测均值：{100*summary['within_fraction_mean']:.2f}%；
  其余来自 15 个方向的均值之间。按等权方差分解计算，不能解释为模式数量。
- 原始参数越过 [-1,1]、被部署限幅的比例：{100*summary['clamped_parameter_fraction']['mean']:.2f}%。

这些量检验“同一观测、同一方向下，噪声是否产生不同的物理轨迹”。
终点分散不等于多峰，方向之间的扇形展开也不等于学到多模态。
本次未加载地图进行碰撞检查，不能据此称为多个安全解，也不能推出绕障同伦模式或闭环成功率。
当前网络仍需用有明确替代通路的场景及碰撞检测补充“多个有效路径”的系统证据。

![所有方向内部](figures/02_within_all_directions.png)
![三维轨迹](figures/03_real_candidates_3d.png)
![统计](figures/04_diversity_statistics.png)
'''
    (out/'REPORT.md').write_text(report)
    print(json.dumps(summary,indent=2));print('COMPLETE',out)

if __name__=='__main__':main()
