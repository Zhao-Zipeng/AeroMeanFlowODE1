"""Reproduce six figures from audited data; no training or source data mutations."""
import os,sys,json
from pathlib import Path
OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
sys.path.insert(0,'/home/zp/.codex/skills/ccf-visual-composer/resources/python')
from ccfa_plot_recipes import PALETTES
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#263747','text.color':'#263747','axes.edgecolor':'#A4AEB9','xtick.color':'#475569','ytick.color':'#475569','axes.unicode_minus':False,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
C=PALETTES['ccfa'];D=json.loads((OUT/'cache/analysis.json').read_text());R=D['runs']; O=D['offline']
by={r['label']:r for r in R}
main=[r for r in R if r['total']==50 and r['source']['global_step']==562500]
def save(fig,name,title,note):
    fig.suptitle(title,x=.075,y=.97,ha='left',fontsize=19,fontweight='bold')
    fig.text(.075,.023,note,fontsize=10,color='#536273',va='bottom')
    fig.subplots_adjust(left=.105 if name=='01_parameter_map' else .075,right=.97,top=.82,bottom=.19,wspace=.3)
    for ext in ['png','svg']:fig.savefig(OUT/'assets'/f'{name}.{ext}',dpi=180)
    plt.close(fig)
def err(ax,x,r,color,label=False):
    lo,hi=np.array(r['ci'])*100;y=r['sr']*100
    ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt='o',color=color,capsize=3,ms=6,lw=1.4)
    if label:ax.annotate(f"{r['k']}/{r['n']}",(x,hi),xytext=(0,6),textcoords='offset points',ha='center',fontsize=10)
def ygrid(ax):ax.grid(axis='y',color='#E5E9EF',lw=.8);ax.set_axisbelow(True)

# 1. Observed parameter coverage. Color is descriptive mean across batches; text keeps repeat range.
ns=[0,10,30,50,100,200];ls=sorted(set(r['lambda_mf']for r in main))
grid=np.full((len(ns),len(ls)),np.nan);groups={}
for i,n in enumerate(ns):
 for j,l in enumerate(ls):
    rs=[r for r in main if r['N']==n and r['lambda_mf']==l]
    if rs:groups[i,j]=rs;grid[i,j]=np.mean([r['sr']*100 for r in rs])
fig,ax=plt.subplots(figsize=(13,6.8));cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#F0F2F5');im=ax.imshow(grid,cmap=cmap,vmin=0,vmax=100,aspect='auto')
for i in range(len(ns)):
 for j in range(len(ls)):
    rs=groups.get((i,j),[])
    if not rs:txt='—'
    elif len(rs)==1:txt=f"{100*rs[0]['sr']:.1f}%"
    else:
        vs=[100*r['sr']for r in rs];txt=f'{min(vs):.0f}–{max(vs):.0f}%'+('*'if any(r['label']=='_8'for r in rs)else '')+f'\n{len(rs)} 次评测'
    ax.text(j,i,txt,ha='center',va='center',fontsize=10,color='white'if grid[i,j]>65 else '#45566B')
ax.set_xticks(range(len(ls)),[f'{v:g}'for v in ls]);ax.set_yticks(range(len(ns)),['0（连续）',10,30,50,100,200]);ax.set_xlabel('MeanFlow 损失权重 λMF');ax.set_ylabel('训练时间网格 N')
fig.colorbar(im,ax=ax,pad=.025,label='安全成功率 / %')
save(fig,'01_parameter_map','01  已有参数探索：高成功率集中在 N=50、λMF=0.5–1',
 '仅展示 epoch 100 的 50 试次批次；分母排除起飞前不稳定。灰格=未测；重复格颜色为批次均值。\n* _8 的 100% 来自原始标签，其中 trial 05 轨迹不完整，待复核。重复批次不代表独立训练种子。')

# 2. N=50 representative complete sweep, all trial OI values (including failed flights).
rs=[by[f'_{i}']for i in range(19,25)]; xs=np.arange(6)
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.7,6.4))
for i,r in enumerate(rs):err(ax,i,r,C[0],True)
ax.set_ylim(0,114);ax.set_yticks(range(0,101,20));ax.set_ylabel('安全成功率 / %');ax.set_title('成功率：中间权重较好');ygrid(ax)
vals=[r['metrics']['oi']['values']for r in rs]
bp=bx.boxplot(vals,positions=xs,widths=.48,patch_artist=True,showfliers=False,medianprops={'color':'#182B3E','lw':1.5})
for patch in bp['boxes']:patch.set_facecolor('#D9EAF0')
rng=np.random.default_rng(42)
for i,v in enumerate(vals):bx.scatter(i+rng.uniform(-.13,.13,len(v)),v,s=11,color=C[0],alpha=.45,zorder=3)
bx.axhline(.5,color=C[1],ls='--',lw=1.6,label='碰撞阈值 0.5 m');bx.legend(loc='upper right',frameon=False,fontsize=10);bx.set_ylabel('每次飞行最小障碍距离 OI / m');bx.set_ylim(0,1.2);bx.set_title('安全裕度：保留失败试次');ygrid(bx)
for a in [ax,bx]:a.set_xticks(xs,[f"{r['lambda_mf']:g}\n{r['label']}"for r in rs]);a.set_xlabel('λMF / 运行编号')
save(fig,'02_weight_safety','02  N=50：λMF=0.5 与 1 接近满成功，但尚不能分出优劣',
 '左：Wilson 95% 区间，仅反映该模型与该场景下的试次不确定性。λ=0.5 展示 _21；另外两次评测见图 03。\n右：每点为一次试次，箱体为四分位范围，中线为中位数；未删除碰撞轨迹。')

# 3. time grid, keep every repeat visible, no connected-line implication.
rs=[r for r in main if r['lambda_mf']==.5];fig,ax=plt.subplots(figsize=(12.7,6.5))
for j,n in enumerate(ns):
 group=[r for r in rs if r['N']==n]; offsets=np.linspace(-.26,.26,len(group))if len(group)>1 else [0]
 for off,r in zip(offsets,group):
    err(ax,j+off,r,C[0]); ax.annotate(f"{r['sr']*100:.4g}%"+('*'if r['label']=='_8'else '')+f"\n{r['label']}",(j+off,100*r['ci'][1]),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
ax.set_xticks(range(len(ns)),['0\n连续采样','10','30','50','100','200']);ax.set_ylim(0,119);ax.set_yticks(range(0,101,20));ax.set_ylabel('安全成功率 / %');ax.set_xlabel('训练时间网格 N（所有模型均为一步生成）');ygrid(ax)
save(fig,'03_time_grid_repeats','03  λMF=0.5：N=50 记录成功率为 100%*、96%、98%',
 'N=50 三批参数相同；N=100 三批参数相同。误差棒为 Wilson 95% 区间，不代表多种子训练不确定性。\n* _8 的 trial 05 缺少完整轨迹与到达时间，100% 尚待复核。N 是训练网格，不是推理迭代次数。')

# 4. inference and callback means, all observed trial means.
rs=[by[f'_{i}']for i in range(19,25)];fig,axes=plt.subplots(1,2,figsize=(12.7,6.3))
for ax,key,title in zip(axes,['pt','callback'],['网络推理 PT','规划回调耗时']):
 vals=[r['metrics'][key]['values']for r in rs]
 bp=ax.boxplot(vals,positions=xs,widths=.5,patch_artist=True,showfliers=True,flierprops={'marker':'.','markersize':4,'alpha':.5},medianprops={'color':'#182B3E'})
 for p in bp['boxes']:p.set_facecolor('#D9EAF0')
 for i,r in enumerate(rs):ax.plot(i,r['metrics'][key]['mean'],'D',color=C[1],ms=5)
 ax.set_xticks(xs,[f"{r['lambda_mf']:g}\n{r['label']}"for r in rs]);ax.set_xlabel('λMF / 运行编号');ax.set_ylabel('每试次平均耗时 / ms');ax.set_title(title);ax.set_ylim(0,5);ygrid(ax)
save(fig,'04_latency','04  N=50：推理均值约 3 ms，成功率差异并非伴随更长迭代',
 '每个样本是一个 trial 的平均耗时；菱形是这些 trial 均值的平均值。箱线图不表示逐帧 p95 / p99。\n规划回调包含更多处理，但仍不是传感器到执行器的完整端到端延迟；两图纵轴保持一致。')

# 5. Unsmoothed training diagnostics, original logged points.
ids=['8','9','24','13'];fig,axes=plt.subplots(1,2,figsize=(12.7,6.5))
for k,col in zip(ids,C):
 cfg=D['configs'][k];label=f"运行 _{k}  N={cfg['meanflow_time_steps']}, λ={cfg['lambda_mf']:g}"
 for ax,curve,ykey in [(axes[0],O[k]['selection_curve'],'J'),(axes[1],O[k]['flow_curve'],'diversity')]:
    ax.plot([a['step']/5625 for a in curve],[a[ykey]for a in curve],color=col,lw=1.15,label=label)
axes[0].set_ylabel('验证集实际选中候选的平均代价 J ↓');axes[0].set_ylim(1.45,6.6);axes[0].set_title('λ=10 的最终权重明显退化')
axes[1].set_ylabel('生成候选 / 目标候选 分散程度比值');axes[1].set_ylim(0,2.5);axes[1].set_title('候选更分散，并不自动带来更安全');axes[1].axhline(1,color='#8492A2',lw=1,ls='--')
for ax in axes:ax.set_xlim(0,100);ax.set_xlabel('训练进度 / epoch');ygrid(ax)
axes[0].legend(frameon=False,fontsize=9,loc='upper left')
save(fig,'05_training_diagnostics','05  训练诊断：需要联合观察候选质量、分散程度和最终闭环表现',
 '固定验证集 200 观测，展示全部记录点、未平滑，非未见场景测试。\n_13 与 _25 的最终模型相同；“分散程度比值”是距离统计量，不是语义模式覆盖率。')

# 6. Offline surrogate mismatch, each unique deployed policy one point, repeat range as vertical segment.
fig,axes=plt.subplots(1,2,figsize=(12.7,6.5));seen=set()
for r in main:
 if r['policy_sha256']in seen:continue
 seen.add(r['policy_sha256']);k=str(r['run']);o=O[k];group=[a for a in main if a['policy_sha256']==r['policy_sha256']]
 y=np.mean([100*a['sr']for a in group]);lo=min(100*a['sr']for a in group);hi=max(100*a['sr']for a in group)
 s=o.get('selection_final',{}).get('val',{}).get('global',{}).get('selection',{});f=o.get('flow_final',{}).get('meanflow',{})
 for ax,x in zip(axes,[s.get('J_selected_true',{}).get('mean'),f.get('diversity_ratio')]):
    if x is None:continue
    col=C[1]if k=='13' else C[0]
    ax.vlines(x,lo,hi,color=col,lw=1.8);ax.scatter([x],[y],s=35,color=col,alpha=.8)
    if k in ['8','9','13','14','22','24']:ax.annotate('_'+k,(x,y),xytext=((-16,9) if k=='8' and ax==axes[1] else (5,4)),textcoords='offset points',fontsize=10)
axes[0].set_xlabel('最终权重：离线选中候选平均代价 J ↓');axes[0].set_title('_9 代价低于 _8，闭环成功率却更低')
axes[1].set_xlabel('最终权重：候选分散程度比值');axes[1].set_title('单纯增加分散程度不足以解释性能')
for ax in axes:ax.set_ylabel('安全成功率 / %');ax.set_ylim(-5,106);ygrid(ax)
save(fig,'06_offline_closed_loop','06  离线指标不能替代闭环结果：当前证据支持联合评价',
 '每点对应一套不同的模型参数；重复批次取均值，竖线为范围，非置信区间。_8 含一条完整性存疑的成功记录。\n缺失指标未填补：左图缺 _17、_18、_22；右图缺 _17。用于描述关联，不作因果结论。')
print('Saved six PNG and six editable SVG figures to',OUT/'assets')
