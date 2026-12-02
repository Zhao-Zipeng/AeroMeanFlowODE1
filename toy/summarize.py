"""Summarize actual seeds, check saved samples/weights, and build a Chinese report."""
import argparse,csv,hashlib,json,math,re
from pathlib import Path
import numpy as np
import torch
from model import Config,Policy,metrics
from run import digest

HERE=Path(__file__).resolve().parent
NAMES={'distribution':'仅分布学习','task':'仅任务优化','joint':'MFI＋任务目标'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',default='results');args=parser.parse_args()
    out=(HERE/args.results).resolve()
    if not out.is_relative_to(HERE):parser.error('results must be inside toy/')
    meta=json.loads((out/'experiment.json').read_text());cfg=Config(**meta['config'])
    if meta['status']!='complete':raise RuntimeError('training incomplete')
    torch.set_num_threads(1)
    with (out/'metrics.csv').open()as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ['method','scenario','phase']and r[k]!='':r[k]=float(r[k])
    final=[r for r in rows if r['phase']=='adaptation'and r['step']==cfg.adaptation_steps]
    checks=[]
    for seed in meta['seeds']:
        folder=out/f'seed_{seed}';snap=np.load(folder/'samples.npz')
        warm=torch.load(folder/'warmup.pt',map_location='cpu',weights_only=True)
        for scenario in cfg.scenarios:
            for method in NAMES:
                ck=torch.load(folder/f'{scenario}_{method}.pt',map_location='cpu',weights_only=True)
                assert ck['initial_policy_sha256']==warm['policy_sha256']
                assert digest(ck['state_dict'])==ck['policy_sha256']
                model=Policy(cfg);model.load_state_dict(ck['state_dict']);model.eval()
                with torch.no_grad():generated=model.sample(torch.tensor(snap['noise'])).numpy()
                key=f'adaptation__{scenario}__{method}__{cfg.adaptation_steps}'
                np.testing.assert_array_equal(generated,snap[key])
                m=metrics(generated,cfg,scenario,snap['reference'])
                r=next(r for r in final if r['seed']==seed and r['scenario']==scenario and r['method']==method)
                for k,v in m.items():assert math.isclose(v,r[k],rel_tol=1e-9,abs_tol=1e-10),(seed,scenario,method,k)
                checks.append({'seed':seed,'scenario':scenario,'method':method,'weights_and_samples_verified':True})
    for name,expected in meta['source_sha256'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected
    aggregate=[]
    for scenario in cfg.scenarios:
        for method in NAMES:
            rs=[r for r in final if r['scenario']==scenario and r['method']==method]
            a={'scenario':scenario,'method':method,'n_seeds':len(rs)}
            for key in ['mode_coverage','valid_fraction','mean_cost','oracle_cost_k','any_valid_k','sliced_w1','mode_0_mass','mode_1_mass','mode_2_mass']:
                vals=[r[key]for r in rs];a[key+'_mean']=float(np.mean(vals));a[key+'_std']=float(np.std(vals,ddof=1))if len(vals)>1 else None
            aggregate.append(a)
    for name,data in [('final_per_seed.csv',final),('summary.csv',aggregate)]:
        with (out/name).open('w',newline='')as f:
            keys=sorted(set().union(*(r.keys()for r in data)));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    (out/'verification.json').write_text(json.dumps({'verified_final_checkpoints':checks,'source_unchanged':True,
        'project_mfi_sha256':hashlib.sha256((HERE.parent/'loss/meanflow_loss.py').read_bytes()).hexdigest(),
        'checks':'Shared initialization hashes, exact regenerated samples, recomputed all final metrics, source hashes'},indent=2))
    def fmt(a,key,scale=1,precision=4):
        v=a[key+'_mean']*scale;d=a[key+'_std']
        return f'{v:.{precision}f} ± {d*scale:.{precision}f}'if d is not None else f'{v:.{precision}f}'
    text=['# 一步生成策略的多解表达与模式保持：实际实验结果\n',
          '实验已完成。全部训练、评估和绘图文件位于 `toy/`，未修改主算法或启动无人机仿真。',
          '这是当前 AeroMeanFlow 生成机制的二维缩减实验：保留 MFI 的公式、一次前向生成和 detached-softmin 任务聚合；没有视觉主干、15 方向格、九维物理解码、评分网络或飞行动力学。不能把这里的有效率称为无人机安全成功率。\n',
          '## 1. 两个问题分别得到了什么证据\n']
    warm=[r for r in rows if r['phase']=='warmup'and r['step']==cfg.warmup_steps]
    text.append(f'**能否表达多个有效解：** 三个种子在 {cfg.warmup_steps:,} 步 MFI 预训练结束时的模式覆盖数为 '+', '.join(str(int(r['mode_coverage']))+'/3'for r in warm)+'。这验证了该二维实现可以一步生成覆盖多个目标模式的样本，不是原始 MeanFlow 与 AeroMeanFlow 的优劣比较。\n')
    for scenario,title in [('equal','三个低代价区域等价'),('unequal','三个区域存在轻微代价差异')]:
        text.append(f'**{title}：** 三种方法均从各自种子的同一预训练权重出发，继续 {cfg.adaptation_steps:,} 步。')
        text.append('| 方法 | 覆盖模式数 / 3 | 有效样本比例 / % | 平均任务代价 ↓ | 每组 K=8 的 oracle 最小代价 ↓ |')
        text.append('|---|---:|---:|---:|---:|')
        for a in aggregate:
            if a['scenario']==scenario:text.append('| '+NAMES[a['method']]+' | '+fmt(a,'mode_coverage',precision=2)+' | '+fmt(a,'valid_fraction',100,2)+' | '+fmt(a,'mean_cost')+' | '+fmt(a,'oracle_cost_k')+' |')
        text.append('\n数值为三个独立训练种子的均值 ± 样本标准差；不是生成样本级置信区间。\n')
    eq={a['method']:a for a in aggregate if a['scenario']=='equal'}
    text.extend([
      '**模式是否丢失：** 等价任务中，仅任务优化的最终覆盖数为 '+', '.join(str(int(r['mode_coverage']))+'/3'for r in final if r['scenario']=='equal'and r['method']=='task')+'；联合训练为 '+', '.join(str(int(r['mode_coverage']))+'/3'for r in final if r['scenario']=='equal'and r['method']=='joint')+'。对照共享同一已学会多模式的初始化，因此这里观察到的是后续优化中的模式减少，而非冷启动时从未学到多解。',
      '**质量与覆盖的取舍：** 仅任务优化得到的有效样本比例更高、代价更低，但集中到少数模式。联合训练相对仅分布学习提高了有效样本比例，并保留多解。对于只要求最小化当前静态任务代价的目标，集中到一个最优解完全可能是合理行为；本实验的额外需求是保留多种可用选择。',
      '**当前还不能推出：** 多模式候选一定改善无人机闭环成功率、原始 MeanFlow 必然坍缩、MFI 等价于熵正则，或联合方法在所有指标上都更好。后续需要真实解码后的候选轨迹及闭环实验建立联系。\n',
      '## 2. 推荐先看的图\n',
      '![多峰分布学习](figures/01_distribution_learning.png)',
      '图 1：从零初始化开始的 MFI 分布学习。背景为目标密度，蓝点为实际生成样本。',
      '![等价任务中的模式保持](figures/02_equal_evolution_seed0.png)',
      '图 2：主图。三行从完全相同的已训练权重开始；列为继续训练的固定进度。散点来自真实模型输出，未手工安排聚类。seed 0 在运行前选定用于主图，seed 1 和 2 的完整图也已导出。',
      '![三个种子的指标](figures/03_metrics_all_seeds.png)',
      '图 3：三个种子的轨迹，粗线为均值，阴影为 ±1 标准差，细线为各个种子。',
      '![三维展示](figures/04_reference_density_3d.png)',
      '图 4：展示用三维视图。橙色表面始终是目标分布密度，不是模型密度；生成点的 z=0，只表示动作位置。',
      '![实际检查点动画](figures/05_training_evolution.gif)',
      '动画使用保存的四个真实训练阶段，没有用插值伪造中间训练过程。\n',
      '## 3. 指标含义与公平性\n',
      '- 固定观测、一个方向、二维动作空间；三个目标模式等权重，高斯标准差 0.10。',
      '- 有效样本：距某个目标中心不超过 0.18；覆盖模式：至少 2% 的所有样本落入该中心有效邻域。不是只按最近中心强行分类。',
      '- 目标高斯本身有尾部，理论上半径 0.18 内的单模式概率约为 '+f'{(1-math.exp(-.18**2/(2*.1**2)))*100:.2f}%'+ '；因此仅分布学习的有效率不以 100% 为拟合目标。',
      '- 每次评估 512 组 × K=8 = 4,096 个样本。训练 K=8、评价 K=8 一致；大量样本仅用于估计分布。',
      '- 每幅散点图等距抽取 1,024 个样本以保证可读性，指标始终使用全部 4,096 个样本。图外样本比例单独标注。',
      '- 预训练之后三个分支均重置 Adam 状态，保持学习率与更新数相同；训练目标/部署噪声/评价噪声使用独立随机数流。',
      '- oracle 选择直接读取解析代价，只是诊断，不是学习评分器的能力，也不是可部署无人机算法。',
      '- 等价代价和带偏好代价两组都在实验前定义；没有根据结果改种子、挑训练阶段或删失败点。完整协议见 `../PROTOCOL.md`。\n',
      '## 4. 可复现性与核验\n',
      f'- CPU，Torch {meta["torch"]}，NumPy {meta["numpy"]}，训练种子 {meta["seeds"]}，每次生成 NFE=1。',
      '- 单元检查包含 MFI 与项目原函数的损失值及参数梯度一致性、远离中心的样本不能算覆盖、有效模式计数、K 分组、一次前向和任务梯度有限性。',
      '- 重新加载全部 18 个最终模型，逐一验证相同初始化哈希、权重哈希、重新生成样本与归档数组完全一致，并重新计算最终指标。见 `verification.json`。',
      '- `metrics.csv` 为所有种子/场景/方法的完整记录；`final_per_seed.csv` 保留最终逐种子结果；`summary.csv` 为种子汇总；`seed_*/samples.npz` 与 `.pt` 可重画与复核。',
      '- 图形包含 PNG、SVG 和 PDF。原始散点为真实数据；SVG/PDF 的文字、坐标与轮廓可编辑，散点层为栅格嵌入以控制文件大小。\n',
      '## 5. 对 AeroMeanFlow 论文的使用建议\n',
      '适合作为机制章节的一幅图，说明在这个受控二维任务中，MFI 分布监督与任务优化能够兼顾多模式覆盖及候选质量。它支持继续在无人机上检验相同假设，但不能单独承担算法创新性或完整性能比较的证明。',
      '下一步在固定真实观测下画原模型的候选轨迹，使用同一方向内多解与整体多方向两种视角，统计可行模式覆盖、候选可行率及选中轨迹质量。'])
    report=re.sub(r'(\|[^\n]*\|)\n\n(?=\|)',r'\1\n','\n\n'.join(text))
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    print(json.dumps(aggregate,ensure_ascii=False,indent=2))
    print('Verified all final checkpoints; wrote REPORT.md and CSV summaries.')

if __name__=='__main__':main()
