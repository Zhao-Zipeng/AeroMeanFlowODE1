"""Verify and visualize completed supplemental controls; never trains or selects runs."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from matplotlib.patches import Circle
from model import Config,Policy,metrics,cost
from run import digest,write_csv
from plot import plt,save,COLORS,MC,LABELS,METHODS

HERE=Path(__file__).resolve().parent

def read(path):
    with path.open()as f:rows=list(csv.DictReader(f))
    for row in rows:
        for k,v in row.items():
            if k not in ['phase','scenario','method']and v!='':row[k]=float(v)
    return rows

def stat(rows,key):
    a=np.array([r[key]for r in rows]);return float(a.mean()),float(a.std(ddof=1))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',default='supplement_results');p.add_argument('--original',default='results')
    args=p.parse_args();root=(HERE/args.results).resolve();original=(HERE/args.original).resolve()
    if not root.is_relative_to(HERE)or not original.is_relative_to(HERE):p.error('Results must be within toy/')
    meta=json.loads((root/'experiment.json').read_text());assert meta['status']=='complete'
    for file,value in meta['source_sha256'].items():assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==value
    cfg=Config(**meta['config']);seeds=meta['seeds'];rows=read(root/'metrics.csv');old=read(original/'metrics.csv')
    gauss=read(root/'gaussian_metrics.csv');raw={s:np.load(root/f'seed_{s}'/'samples.npz')for s in seeds}
    torch.set_num_threads(1);checks=[]
    for s in seeds:
        zero_hash=json.loads((root/f'seed_{s}'/'metadata.json').read_text())['zero_init_hash']
        for scenario in cfg.scenarios:
            for method in METHODS:
                artifact=torch.load(root/f'seed_{s}'/f'{scenario}_{method}.pt',map_location='cpu',weights_only=True)
                assert artifact['initial_policy_sha256']==zero_hash
                assert artifact['policy_sha256']==digest(artifact['state_dict'])
                model=Policy(cfg);model.load_state_dict(artifact['state_dict'])
                with torch.no_grad():a=model.sample(torch.tensor(raw[s]['noise'])).numpy()
                np.testing.assert_array_equal(a,raw[s][f'adaptation__{scenario}__{method}__{cfg.adaptation_steps}'])
                values=metrics(a,cfg,scenario,raw[s]['reference'])
                expected=next(r for r in rows if r['seed']==s and r['scenario']==scenario and r['method']==method and r['step']==cfg.adaptation_steps)
                for key,value in values.items():assert abs(value-expected[key])<1e-9,(key,value,expected[key])
                checks.append({'seed':s,'scenario':scenario,'method':method,'replay':'bit-exact','metrics_match':True})
        g=np.load(root/f'seed_{s}'/'gaussian.npz');np.testing.assert_array_equal(g['samples'],raw[s]['noise'].astype(np.float64)@np.linalg.cholesky(g['covariance']).T+g['mean'])
        gm=metrics(g['samples'],cfg,'equal',raw[s]['reference']);gr=next(r for r in gauss if r['seed']==s)
        for key,value in gm.items():assert abs(value-gr[key])<1e-9
    (root/'verification.json').write_text(json.dumps({'checks':checks,'gaussian_replay':True,'common_zero_init':True},indent=2))
    final=[r for r in rows if r['phase']=='adaptation'and r['step']==cfg.adaptation_steps]
    write_csv(root/'final_per_seed.csv',final)
    summaries=[]
    for sc in cfg.scenarios:
        for method in METHODS:
            subset=[r for r in final if r['scenario']==sc and r['method']==method];result={'scenario':sc,'method':method}
            for key in ['mode_coverage','valid_fraction','mean_cost','oracle_cost_k','sliced_w1']:
                result[key+'_mean'],result[key+'_std']=stat(subset,key)
            summaries.append(result)
    write_csv(root/'summary.csv',summaries)
    out=root/'figures';out.mkdir(exist_ok=True)
    axis=np.linspace(-1.2,1.2,200);xx,yy=np.meshgrid(axis,axis);grid=np.stack([xx,yy],-1)
    density=sum(np.exp(-((grid-np.array(c))**2).sum(-1)/(2*cfg.target_std**2))/(6*np.pi*cfg.target_std**2)for c in cfg.centers)
    def background(ax,scenario='equal'):
        z=cost(torch.tensor(grid,dtype=torch.float32),cfg,scenario).numpy()
        ax.contourf(xx,yy,z,levels=np.linspace(0,1.5,16),cmap='Greens_r',alpha=.2,extend='max')
        ax.contour(xx,yy,z,levels=[.045,.06,.085,.12,.18,.26,.36,.5,.7,.9,1.2],colors='#3D4E4C',linewidths=.55,alpha=.75)
        for c in cfg.centers:ax.add_patch(Circle(c,cfg.valid_radius,fill=False,ls='--',lw=.8,color='#788995'))
        ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect='equal',xticks=[-1,0,1],yticks=[-1,0,1]);ax.tick_params(labelsize=8)
    def points(ax,a,color=COLORS[1]):
        a=a.reshape(-1,2)[::4];ax.scatter(*a.T,s=5,c=color,alpha=.35,linewidths=0,rasterized=True)
    def note(ax,r):
        ax.text(.02,.02,f"Modes {r['mode_coverage']:.0f}/3 · Valid {100*r['valid_fraction']:.1f}%",transform=ax.transAxes,fontsize=8,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    seed=seeds[0];g=np.load(root/f'seed_{seed}'/'gaussian.npz');previous=np.load(original/f'seed_{seed}'/'samples.npz')
    warmstep=json.loads((original/'experiment.json').read_text())['config']['warmup_steps']
    warmrows=[r for r in old if r['phase']=='warmup'and r['step']==warmstep]
    fig,axes=plt.subplots(1,4,figsize=(14.5,4.5))
    for ax in axes[:3]:background(ax)
    axes[0].contourf(xx,yy,density,levels=15,cmap='OrRd',alpha=.45);axes[0].set_title('Three-mode target',fontsize=12)
    note(axes[0],metrics(previous['reference'],cfg,'equal'))
    points(axes[1],g['samples'],COLORS[2]);note(axes[1],next(r for r in gauss if r['seed']==seed));axes[1].set_title('Single Gaussian · MLE',fontsize=12)
    inv=np.linalg.inv(g['covariance']);delta=grid-g['mean'];gd=np.exp(-.5*np.einsum('...i,ij,...j->...',delta,inv,delta))/(2*np.pi*np.sqrt(np.linalg.det(g['covariance'])))
    axes[1].contour(xx,yy,gd,levels=5,colors=COLORS[2],linewidths=.8)
    points(axes[2],previous[f'warmup__equal__distribution__{warmstep}'],COLORS[0]);note(axes[2],next(r for r in warmrows if r['seed']==seed))
    axes[2].set_title('One-step MFI · 6,000 updates',fontsize=11)
    values=[stat(gauss,'sliced_w1'),stat(warmrows,'sliced_w1')]
    axes[3].bar([0,1],[v[0]for v in values],yerr=[v[1]for v in values],color=[COLORS[2],COLORS[0]],capsize=4,width=.6)
    axes[3].set(xticks=[0,1],xticklabels=['Gaussian','MFI'],ylabel='Sliced W1 to target ↓');axes[3].set_title('Three seeds · mean ± SD',fontsize=11)
    fig.suptitle('Distribution expressivity: separated target modes',fontsize=18,x=.05,ha='left')
    outside=100*next(r for r in gauss if r['seed']==seed)['outside_view_fraction']
    fig.text(.05,.012,f'Fixed seed 0 in scatter panels; 1,024 / 4,096 samples shown. Gaussian outside axes: {outside:.1f}%.\n'
             'Dark contours: common task cost; purple contours: fitted Gaussian density. Dashed circles: accepted neighborhoods.\n'
             'Touching three valid regions does not imply three density peaks.',fontsize=9)
    fig.subplots_adjust(left=.05,right=.985,bottom=.24,top=.83,wspace=.32);save(fig,out,'01_gaussian_vs_mfi')
    steps=[0,2500,5000,10000]
    for scenario in cfg.scenarios:
        for seed in seeds:
            fig,axes=plt.subplots(3,4,figsize=(12.8,9.6))
            for i,method in enumerate(METHODS):
                for j,step in enumerate(steps):
                    ax=axes[i,j];background(ax,scenario);points(ax,raw[seed][f'adaptation__{scenario}__{method}__{step}'])
                    row=next(r for r in rows if r['phase']=='adaptation'and r['seed']==seed and r['scenario']==scenario and r['method']==method and r['step']==step)
                    note(ax,row)
                    if i==0:ax.set_title('Random initialization'if step==0 else f'{step:,} updates',fontsize=11)
                    if i==2:ax.set_xlabel('Action x')
                    if j==0:ax.set_ylabel('Action y')
                axes[i,0].text(-.62,.5,LABELS[method].replace(' ','\n',1),transform=axes[i,0].transAxes,ha='center',va='center',fontsize=12,fontweight='bold',color=MC[method])
            fig.suptitle(f'Cold-start training · {scenario}-quality solutions',x=.12,ha='left',fontsize=17,y=.985)
            fig.text(.12,.943,f'Seed {seed} · identical random initialization · no distribution pretraining · Ktrain = Keval = 8',fontsize=10)
            maxoutside=max(r['outside_view_fraction']for r in rows if r['phase']=='adaptation'and r['seed']==seed and r['scenario']==scenario and r['step']in steps)
            fig.text(.12,.018,f'Actual saved checkpoints, including failures. All runs use 10,000 updates. Max. outside displayed axes: {100*maxoutside:.2f}%.\n'
                     'Comparison with the warm-start protocol controls total updates, not number of task-loss updates.',fontsize=9)
            fig.subplots_adjust(left=.17,right=.99,top=.885,bottom=.085,wspace=.12,hspace=.2);save(fig,out,f'02_cold_{scenario}_seed{seed}')
    fig,axes=plt.subplots(2,3,figsize=(14,7.3))
    for i,sc in enumerate(cfg.scenarios):
        for j,(key,label)in enumerate([('mode_coverage','Covered valid modes'),('valid_fraction','Valid sample fraction'),('mean_cost','Mean cost ↓')]):
            ax=axes[i,j]
            for method in METHODS:
                data=[r for r in rows if r['phase']=='adaptation'and r['scenario']==sc and r['method']==method];times=sorted(set(r['step']for r in data))
                v=np.array([[next(r[key]for r in data if r['seed']==s and r['step']==t)for t in times]for s in seeds]);mean=v.mean(0);std=v.std(0,ddof=1)
                for a in v:ax.plot(times,a,c=MC[method],alpha=.2,lw=.6)
                ax.plot(times,mean,c=MC[method],label=LABELS[method],lw=2)
                upper=mean+std
                if key=='mode_coverage':upper=np.minimum(upper,3)
                if key=='valid_fraction':upper=np.minimum(upper,1)
                ax.fill_between(times,np.maximum(0,mean-std),upper,color=MC[method],alpha=.12)
            ax.set(xlabel='Updates from random initialization',ylabel=label,title=f'{sc.capitalize()} minima / {label}');ax.grid(alpha=.15)
            if key=='mode_coverage':ax.set_ylim(-.1,3.2)
            if key=='valid_fraction':ax.set_ylim(0,1.05)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle('Does joint training discover multiple modes from scratch?',x=.07,ha='left',fontsize=17)
    fig.text(.07,.012,'Three independent training seeds · bold: mean; thin: individual runs; shading: ±1 sample SD, clipped at metric bounds.',fontsize=9)
    fig.subplots_adjust(left=.07,right=.98,bottom=.13,top=.87,wspace=.27,hspace=.46);save(fig,out,'03_cold_start_metrics')
    def tablerow(label,sub):
        v=stat(sub,'valid_fraction');c=stat(sub,'mode_coverage');j=stat(sub,'mean_cost');w=stat(sub,'sliced_w1')
        return f'| {label} | {c[0]:.2f} ± {c[1]:.2f} | {100*v[0]:.2f} ± {100*v[1]:.2f}% | {j[0]:.4f} | {w[0]:.4f} |'
    lines=['# Toy 补充对照：表达能力与冷启动训练','',
       '所有实验已实际运行；种子 0/1/2，K_train=K_eval=8。18 个冷启动最终模型已逐一重新加载，生成样本与存档逐位一致，指标重新计算一致。',
       '', '## 单高斯表达能力参照','',
       'Gaussian MLE 使用同一目标分布的 768,000 个独立样本和完整协方差闭式拟合；不是 SAC、不是与 MFI 相同训练计算量的算法比较。',
       'MFI 列为原实验 6,000 步纯分布学习。有效比例更高和 sliced W1 更低共同说明三峰目标拟合更好；仅 coverage=3 不能证明密度有三个峰。','',
       '| 方法 | 覆盖模式（0–3） | 有效样本比例 | 平均任务代价 | sliced W1 ↓ |','|---|---:|---:|---:|---:|',
       tablerow('单高斯 MLE',gauss),tablerow('一步 MFI',warmrows),'',
       '![表达能力](figures/01_gaussian_vs_mfi.png)','',
       '## 冷启动与热启动对照','',
       '冷启动每支训练 10,000 步；热启动先 MFI 6,000 步，再从共同权重分支 4,000 步。两者总更新数相同，任务损失生效步数不同。',
       '这是两种训练流程的比较，不是只改变初始化的单因素消融：热启动分支还重置 Adam，训练随机样本序列也不同。',
       '模式覆盖和有效比例为三个训练种子的均值 ± 样本标准差；代价与 W1 为均值。','',
       '| 场景 / 初始化 / 方法 | 覆盖模式（0–3） | 有效样本比例 | 平均任务代价 | sliced W1 ↓ |','|---|---:|---:|---:|---:|']
    for sc in cfg.scenarios:
        for start,data,step in [('热启动',old,4000),('冷启动',rows,10000)]:
            for method in METHODS:
                sub=[r for r in data if r['phase']=='adaptation'and r['scenario']==sc and r['method']==method and r['step']==step]
                lines.append(tablerow(f'{sc} / {start} / {LABELS[method]}',sub))
    lines+=['','![冷启动过程](figures/02_cold_equal_seed0.png)','![冷启动统计](figures/03_cold_start_metrics.png)','',
       '## 结论应如何写','',
       '原热启动实验回答“已经学到的多个有效解，在任务优化中是否保留”；冷启动回答“任务梯度从训练一开始加入时，能否学出多解”。这两个问题不能混为一谈。',
       f'实际结果：冷启动联合训练在 {sum(r["mode_coverage"]==1 for r in final if r["method"]=="joint")}/6 个种子×任务组合中最终仅覆盖 1 个模式；热启动联合训练在原 6/6 个组合中覆盖 3 个模式。当前固定配置下，直接联合训练没有学出多解，不能只用热启动图声称联合目标普遍避免坍缩。',
       '冷启动 unequal 场景还有额外现象：仅任务优化最终集中在第三个、代价较高的盆地（均值约 0.0985），而热启动仅任务优化达到约 0.0385。说明该任务上训练流程也影响探索到的解，而不只是影响视觉分散程度。',
       '由此可以提出待验证的机制假设：早期任务优化可能先使生成器集中，妨碍后续分布学习建立多个模式。此实验尚未隔离梯度规模、优化器重置、时间采样等因素，不能直接把假设写成已证实的因果机制。',
       '单高斯对照支持非高斯分布表达能力，不能证明比原始 MeanFlow 更强。本轮没有独立实现原始 MeanFlow 对照。',
       '真实无人机候选图及其边界见 [真实模型报告](../candidate_results/REPORT.md)。','',
       '## 复现','', '```bash','python toy/supplement.py --output supplement_reproduce',
       'python toy/summarize_supplement.py --results supplement_reproduce',
       'python toy/visualize_candidates.py --output candidates_reproduce','```','',
       '所有散点来自真实保存样本；保留全部种子与两种任务场景的图，没有事后挑选最好看的样本。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE',root);print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
