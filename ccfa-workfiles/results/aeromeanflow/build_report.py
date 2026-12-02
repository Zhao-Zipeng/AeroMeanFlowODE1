"""Build append-only Feishu XML and a local Markdown copy from audited results."""
import hashlib,json,math
from html import escape
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
D=json.loads((OUT/'cache/analysis.json').read_text());R=D['runs'];by={r['label']:r for r in R};xml=[];md=[]
def h(level,text):xml.append(f'<h{level}>{escape(text)}</h{level}>');md.append('#'*level+' '+text+'\n')
def p(text):xml.append('<p>'+escape(text)+'</p>');md.append(text+'\n')
def table(headers,rows):
    xml.append('<table><thead><tr>'+''.join('<th><p>'+escape(str(c))+'</p></th>'for c in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td><p>'+escape(str(c))+'</p></td>'for c in row)+'</tr>'for row in rows)+'</tbody></table>')
    md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |'for row in rows)+'\n')
def fig(name,caption):
    xml.append(f'<img path="@./ccfa-workfiles/results/aeromeanflow/assets/{name}.png" width="800" name="{escape(name)}"/>');p(caption);md.append(f'![{caption}](assets/{name}.png)\n')
def metric(r,k,precision=4):
    a=r['metrics'][k]
    return 'N/A'if a['mean']is None else f"{a['mean']:.{precision}f} ± {a['std']:.{precision}f}"
def rate(r):return f"{r['k']}/{r['n']} = {r['sr']*100:.2f}%"

xml.append('<hr/>')
h(1,'已有结果分析与可视化｜2026-09-22 增补')
p('本节为新增分析，原有表格、命令和实验材料全部保留。统计来源为本项目现有评测记录、评测时保存的权重快照与训练诊断日志；没有启动新实验，也没有修改原始记录。图中保留原始成功标签，对发现的数据异常另行注明。')
h(2,'一、当前结果说明了什么')
p('目前可以支持的判断是：AeroMeanFlow 在 forest/map8、固定 100 m 起终点任务中，已经找到兼顾较高安全成功率和约 3 ms 平均推理时间的配置。最值得继续验证的是 N=50、λMF=0.5；λMF=1 可作为相邻对照。当前证据主要支持“这一实现和配置在该任务中有效”，还不足以证明跨场景泛化、相对原始 MeanFlow 的独立改进，或多模态保持机制已被验证。')
p('建议以 _21 的结果作为当前代表：49/50 安全成功（98.00%），50/50 到达，OI=0.7718±0.1138 m，AJ=4.7912±0.1819 m/s³，TL=103.9705±1.8694 m，TS=17.8100±0.2529 s，AS=5.8375±0.0325 m/s，PT=3.0087±0.1710 ms。这里的“±”是试次间样本标准差，不能解释为训练种子间误差。')
p('同一模型参数的另外两次评测记录为 100% 和 96%，但 100% 批次存在一条轨迹完整性异常，不能直接用作“50 次完整飞行全部验证成功”的证据。λMF=1 的 _22 为 47/48=97.92%；若以全部 50 次为分母，则是 94.00%。这两种分母都应保留。')

h(2,'二、统计范围与可比口径')
p('共核对 AeroMeanFlow_3 至 _25 的 27 个评测目录、1,338 条试次记录；排除 19 条起飞前不稳定记录后有 1,319 条。按完整 policy 参数逐张量计算哈希，共识别 21 套不同参数，其中包含一套 epoch 80。主参数图使用 epoch 100 的 25 个 50 试次批次，共 1,250 条记录、排除起飞前不稳定后 1,231 条，对应 20 套不同模型参数。_3 的 38 试次批次及 epoch 80 批次列入附注，不混入主参数图。')
p('所有 27 个 benchmark_identity.json 中记录的评测配置一致：forest/map8；起点 (0,0,2)，终点 (100,0,2)；到达半径 5 m；超时 60 s；碰撞阈值 0.5 m；8 个噪声候选；fresh 噪声；student_min_cost 选择；控制间隔 0.02 s。训练配置均为 seed=42、100 epochs、batch=64、full backbone；除 λMF、训练时间网格 N 与 CUDA 设备编号外，记录的训练配置一致，数据与诊断集指纹一致。配置一致不等于已验证所有运行时系统状态完全一致。')
p('安全成功率 SR：成功且未被碰撞判据判失败的次数 / 排除 preflight_unstable 后的试次。到达率只表示进入目标区域；当前 terminate_on_collision=false，因此“发生碰撞但最后到达”会使到达率很高，而安全成功率较低。OI 使用整段记录轨迹在模拟器折叠坐标下的最小障碍距离；AJ 使用全记录的有效速度差分区间。TL、AS 等保留失败飞行；TS 仅对有到达时间的记录统计，并不限定为无碰撞成功。')
p('PT 是每次飞行的平均推理耗时再做跨试次平均，不是所有帧统一加权的平均，也不是端到端控制延迟。Wilson 95% 区间采用试次近似独立的二项模型，仅作该模型、该场景下的不确定性提示；不覆盖训练随机性、同地图相关性和超参数筛选偏差。未据此宣称显著优于其他方法。')

h(2,'三、参数探索：关注有效区间，而不是只报最高点')
fig('01_parameter_map','图 1｜已有参数覆盖与安全成功率。灰格为没有对应结果的组合；重复评测保留范围。带星号的 100% 有一条完整性存疑记录，详见第七节。')
p('N=50、λMF=0.5–1 是目前最有希望的区间，但不能概括成“λ 越大越好”或“离散时间越多越好”。例如 N=100 时，λMF=10 的两个批次均为 0%，而 λMF=50 又达到 86%；这表明响应明显非单调，需要结合最终权重的训练状态解释。')
table(['N=50 运行','λMF','安全成功 / 可评试次','全 50 次成功率','OI / m','PT / ms'],[
    [r['label'],f"{r['lambda_mf']:g}",rate(r),f"{100*r['raw_sr']:.2f}%",metric(r,'oi'),metric(r,'pt')]
    for r in [by[f'_{i}']for i in range(19,25)]])
fig('02_weight_safety','图 2｜N=50 的权重扫描与逐试次 OI 分布。左侧区间不支持区分 λMF=0.5 与 1 谁更优；右侧保留失败记录，避免只分析成功轨迹。')
p('λMF=0.5 的 _21 与 λMF=1 的 _22 分别只有 1 次飞行碰撞，成功率十分接近。_21 的平均 OI 更大、平均飞行时间更短，适合作为下一阶段的主配置，但这一选择是基于本轮探索的工程判断，不是已经确认的统计最优。其他权重的碰撞尾部更明显，尤其 λMF=0.1、0.25、5；仅看平均轨迹长度或到达率会掩盖这种差异。')
fig('03_time_grid_repeats','图 3｜固定 λMF=0.5 的训练时间采样比较，同一权重的各次评测分别绘制。标签中的后缀对应测试目录，不代表新的训练种子。')
p('固定 λMF=0.5：N=0、10、30、50、100、200 的记录成功率依次为 90%、28.57%、88%、96–100%（100% 待复核）、62–78%、75.51%。其中 N=50 的两次未发现上述缺失到达时间问题的批次为 96% 和 98%。当前可说 N=50 是优先候选；还不能据此把“50”定义成普遍最优值。')
p('这里的 N 是训练时 t 的采样网格：N=0 使用连续采样，N>0 从 {1/N,…,1} 均匀采样。所有结果仍为一步 MeanFlow 生成，N=50 不表示推理做 50 步。改变 N 同时改变时间分辨率和抽到 t=1 的概率，因此本轮扫描也没有单独隔离这两种因素。')

h(2,'四、效率与原表基线应该怎样解读')
fig('04_latency','图 4｜N=50 的每试次推理与规划回调耗时分布。菱形为均值；这里没有逐帧 p95/p99 统计，不作严格实时性保证。')
p('N=50 的 _19–_24 六个批次，PT 均值在 2.9737–3.0395 ms，明显性能差异没有伴随更多生成迭代。相同 _8 参数的另一批次 PT 为 3.1774 ms，也说明几十分之一毫秒的变化可能来自运行波动，不能直接解释成算法加速。_15 的 PT 为 4.5459±1.4022 ms，应另查资源占用和时序日志；它也不能被解释成 N=100 必然更慢。')
old=json.loads((OUT/'cache/feishu-tables.json').read_text())[0]
table(['方法 / 来源','安全成功率','OI / m','TS / s','PT / ms'],[
    ['YOPO / 原飞书表',old[7][1],old[7][3],old[7][6],old[7][8]],
    ['AERO / 原飞书表',old[8][1],old[8][3],old[8][6],old[8][8]],
    ['AeroMeanFlow _21 / 本地逐试次核对',rate(by['_21']),metric(by['_21'],'oi'),metric(by['_21'],'ts'),metric(by['_21'],'pt')]])
p('以上是对现有表值的并列整理，尚不是经过统一复核的基线结论。YOPO、AERO 等原表基线的对应 50 次原始日志未在本轮定位到；本地另有其他权重的 5 次基线评测，不能替代原表数据。现有 benchmark 代码还对 student 增加了离线 OI≤0.5 m 时将成功覆盖为失败的规则，baseline 分支没有同样处理，必须统一后才能写正式方法比较。')
p('原表中多种方法到达率很高、但安全成功率为 0，这与“碰撞后继续飞行”的统计设置有关，不能解读成它们不会导航。当前表值提示 AeroMeanFlow 值得继续对比 AERO；YOPO 的 PT 1.7683 ms 也低于 _21 的 3.0087 ms，因此现有材料不支持“所有基线中推理最快”的说法。')

h(2,'五、训练诊断与多模态：结果真正揭示的矛盾')
fig('05_training_diagnostics','图 5｜固定验证集上的实际选中候选代价与候选分散程度，保留全部记录点。_13 在训练后期出现明显退化；不能把最终权重失败等同于其整个训练过程始终无效。')
p('_13 / _25 的最佳离线选中代价约为 1.6823，对应 step 232000；step 534000（约 epoch 94.93）升至 6.3016，epoch 100 最终仍为 2.8670。当前闭环测试使用的是 epoch 100，而不是这个早期最佳权重。优先验证早期最佳权重与最终权重的差别，比继续把 λMF=10 标记为“天然无效”更有诊断价值。图示只能确认后期退化现象，尚未证明其梯度或优化原因。')
fig('06_offline_closed_loop','图 6｜最终模型的离线指标与闭环表现。重复权重先归组，缺失日志不填补；点和竖线分别表示重复批次均值与范围，不是新的训练样本。')
p('例一：_9 的离线选中代价 1.6326 比 _8 的 1.6642 更低，二者候选分散程度比值也十分接近（0.3057 对 0.3032），但 _9 同参数三次闭环成功率仅 62%、72%、78%，_8 同参数另两次较完整评测为 96%、98%。所以固定验证集上的平均代价，不足以替代闭环场景中的安全表现。')
p('例二：N=50 时，λMF 从 0.5 到 2、5，候选分散程度比值从 0.3032（取 _8 日志，与 _21 参数一致）增至 0.3968、0.6399，而代表批次成功率从 98% 降至 80%、59.57%。N=100、λMF=10 的比值更达到 1.3049，闭环却全部失败。这不表示多模态没有用；它说明“样本更分散”不是“覆盖了更多安全可行的绕障模式”。')
p('对论文主线的直接启示：现在更有依据提出“如何在一步生成预算下，同时得到可用的多解候选并可靠选择可执行方案”这一问题。MeanFlow 承担一步生成机制；真正需要实验建立的优势是有效模式覆盖、候选可行性和选择可靠性的共同改善。现有参数扫描还不是两个模块的因果消融，不能单凭这些结果宣称已证明多模态保持或相对原始 MeanFlow 的独立创新。')

h(2,'六、重复评测与代表模型的证据边界')
table(['相同参数组','各批次记录成功率','可以支持什么'],[
    ['_8、_8:_、_21','100%*、96%、98%','同一最终模型在不同运行批次有波动；*批次完整性待复核'],
    ['_9、_9:_1、_11','62%、72%、78%','16 个百分点的重复评测波动；不是三个训练种子'],
    ['_13、_25','均 0/49','同一退化最终模型的重复失败，不是两套独立训练结果'],
    ['_3、_3:_1','34/50、23/38','同一 epoch 100 模型；后者是未满 50 次的批次'],
    ['_3:_2','41/50 = 82%','epoch 80 参数，与 _3 的 epoch 100 不同，应单列']])
p('以上相同参数结论来自评测目录内 checkpoint_snapshot.pt 的 policy 状态哈希，不是仅依据运行编号或超参数相同。全部训练配置的 seed 均为 42，不能把重复目录数量写成训练种子数量。_21 的 Wilson 95% 区间约 89.50%–99.65%，_22 约 89.10%–99.63%；现阶段优先验证可重复性，不宜围绕 98.00% 和 97.92% 的微小差值设计结论。')

h(2,'七、数据核验发现：原始材料保留，问题单独列出')
p('1. _8 / best_forest_50 / trial 05：trials.csv 中 success=1、reached_goal=1、metrics_valid=1，但 time_to_success_s 为空；trajectory.csv 只有 346 个采样，末点约 (23.36,-8.24,1.40)，记录路径长度 27.2335 m，尚未进入 100 m 目标附近。可以确认记录链不完整或状态与轨迹不一致，暂不能确认原因，也不擅自把它改成失败。原批次 SR 保留 100%*；其 TL 均值 102.3168 m 受短记录影响，TS 均值实际只有 49 个样本，均不宜直接作为完整 50 次指标引用。')
p('2. 原表把 _13 和 _25 放在同一行，但当前该行 OI=0.0448±0.0445 m 对应 _13；_25 本地为 0.0563±0.0796 m，PT=3.0118±0.1434 ms。二者参数相同、成功率均为 0，但评测指标不是同一组值。新增汇总将它们分开；原表保持不变。')
p('3. 本轮检查的训练文件中有 14 项读取问题：_17 有 7 个诊断/摘要文件缺失；_18 的 selection_metrics.json 无法解码；_21 的 flow_metrics.json、validation_loss_metrics.json 为空；_22 的 run_summary.json、validation_loss_metrics.json 为空，selection_metrics.json 损坏；_24 的 validation_loss_metrics.json 为空。图中不插值补造；_21 的分散程度讨论明确引用参数一致的 _8 日志。完整问题清单保存在本地分析 JSON 中。')
p('4. 已读取的 27 份 summary 与 trials 的成功/到达计数及所核对均值、标准差没有发现数值不一致；这不等于所有轨迹完整性均已证明。评测快照的文件哈希与 benchmark_identity 记录一致。当前核验基于已有 CSV、汇总与快照，没有重算外部地图上的全部距离或重新运行仿真。')
p('5. 目录 best_forest_50 中，除 _3:_2 使用 epoch80_inference.pt 外，其余 26 个批次均使用 epoch100_inference.pt。训练摘要中的 best_step_* 往往是另一个检查点。论文和图注应写实际权重，避免以目录名推断“最佳模型”。')

h(2,'八、基于当前结果，下一批实验的优先级')
table(['优先级','最小实验 / 核查','要回答的问题'],[
    ['P0','补查 _8 trial 05 的录包/状态链；统一 baseline 与 student 的碰撞、OI、失败统计；保存配置与权重哈希','先确保表值代表完整且可比的飞行'],
    ['P1','固定 N=50、λMF=0.5 与 1；至少 3 个独立训练种子；在未用于调参的地图、起终点上评测','当前较好配置能否跨训练随机性与场景保持优势'],
    ['P1','同协议比较 _13/_25 的 best_step_0232000 与 epoch100，必要时加入 epoch80','失败主要来自后期退化，还是该配置整体不适合闭环'],
    ['P2','统一 backbone、候选数、数据与训练预算：原始 MeanFlow 目标、仅任务目标、二者联合；需要时加候选选择模块消融','MeanFlow 约束与任务优化分别贡献什么，联合是否必要'],
    ['P2','构造存在多条可行绕行路径的观测；评估有效模式覆盖、各模式可行率、选中候选相对 oracle 的后悔值及闭环切换','多模态体现为可用路线，而不是单纯增大点间距离'],
    ['P3','对主模型与统一基线报告相同设备上的逐帧 PT/回调 p50、p95、p99、截止时间违约率及 K 扫描','一步生成的时延优势在真实预算下是否成立']])
p('建议近期先固定 _21 对应配置继续补证据，同时保留 _22 作为相邻对照；暂停无边界扩大 λMF/N 扫描。先完成记录完整性与统一基线，再补多种子、未见场景和机制消融，最能把现有“有一定效果”推进成可以支撑论文的证据链。以上为实验建议，本次未执行新训练或测试。')

h(2,'九、可追溯数据与复现文件')
p('所有新增文件位于当前项目 ccfa-workfiles/results/aeromeanflow/：closed_loop_summary.csv 为全部 27 个评测目录的独立汇总；cache/analysis.json 保存逐试次摘录、训练诊断、参数哈希、源文件 SHA256 和读取问题；assets/ 内为 6 张 PNG 与对应可编辑 SVG；analyze_results.py、plot_results.py、build_report.py 可从现有材料重建分析。原始数据仍位于 outputs/AeroMeanFlow_*/best_forest_50*/ 和 saved/AeroMeanFlow_*/。')
p('指标实现核对：eval/aero_moe_controller_benchmark.py（安全成功覆盖、OI/AJ/TL/TS、按试次聚合）；训练时间采样核对：loss/meanflow_loss.py。原表基线来源为本飞书文档新增前的内容快照。归档日期：2026-09-22。')
xml.append('<source path="@./ccfa-workfiles/results/aeromeanflow/closed_loop_summary.csv" name="AeroMeanFlow_27批次结果核对_20260922.csv"/>')
(OUT/'append.xml').write_text('\n'.join(xml))
(OUT/'analysis.md').write_text('\n'.join(md))
trace=ROOT/'outputs/AeroMeanFlow_8/best_forest_50/trials/forest_map8_trial05/trajectory.csv'
notes=dict(anomaly=dict(run='_8',trial_id=5,recorded_success=1,recorded_reached_goal=1,missing_time_to_success=True,trajectory_samples=346,last_position=[23.360404394081186,-8.237647597548053,1.403827738078975],source=str(trace.relative_to(ROOT)),sha256=hashlib.sha256(trace.read_bytes()).hexdigest()),preserved_raw_values=True)
(OUT/'cache/integrity_notes.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2))
print('Prepared',len(xml),'top-level chunks;',len((OUT/'analysis.md').read_text()),'Markdown characters')
