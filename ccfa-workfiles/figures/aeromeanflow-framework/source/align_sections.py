"""Package the imagegen-authored B--E framework and Feishu replacements."""
from pathlib import Path
import html
import json
import re
import shutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/zp/.codex/generated_images/01a15849-ffce-7062-855e-e572546c5443/exec-08c99e49-915b-495c-bdd9-843aefd66cd6.png')
shutil.copyfile(SOURCE, ROOT / 'framework.png')

caption = r'''Overview of AeroMeanFlow. The four regions follow Sections~\ref{sec:distribution}--\ref{sec:joint}: (B) one-step conditional terminal distribution learning with quality-aware references and MeanFlow supervision; (C) budget-aware harmonic optimization of reconstructed trajectories within each primitive; (D) total- and safety-cost regression and ranking over all $PK$ candidates; and (E) joint training and online planning. The three losses jointly update the shared model. Online planning selects the candidate with the lowest predicted total cost, reconstructs a quintic trajectory, and sends references to the controller. The ESDF and auxiliary safety-cost head are used only during training. Shared $g_\theta$ comprises the backbone and terminal head; $\mathrm{sg}$ denotes stop-gradient. Candidate grids, cost bars, and spatial scenes are schematic.'''
overview = r'''As illustrated in Fig.~\ref{fig:framework}, AeroMeanFlow is organized around four components that correspond to the following methodology subsections. One-step conditional terminal distribution learning uses quality-aware references to supervise a conditional MeanFlow model (Section~\ref{sec:distribution}). Budget-aware harmonic optimization improves generated candidate sets through differentiable trajectory costs (Section~\ref{sec:harmonic}), while decision-aligned cost learning combines numerical regression with ranking over the complete candidate pool (Section~\ref{sec:cost-prediction}). These objectives jointly train a shared generation--evaluation network. During online planning, batched one-step inference produces terminal candidates and predicted costs, and the selected terminal is reconstructed into a quintic trajectory for receding-horizon execution (Section~\ref{sec:joint}).'''
(ROOT / 'source/caption.tex').write_text('\\caption{' + caption + '}\n')
latex = r'''\section{Methodology}
\label{sec4}

\subsection{Overview}
\label{sec:overview}

''' + overview + r'''

\begin{figure*}[!t]
    \centering
    \includegraphics[width=0.98\textwidth]{fig/aeromeanflow_framework.pdf}
    \caption{''' + caption + r'''}
    \label{fig:framework}
\end{figure*}
'''
(ROOT / 'source/overview.tex').write_text(latex)
(ROOT / 'build/overview-insertion.xml').write_text('<pre lang="latex" wrap="true"><code>' + html.escape(latex).replace('\n', '<br/>') + '</code></pre>\n')

def rich_math(text):
    return ''.join('<latex>' + html.escape(part) + '</latex>' if i % 2 else html.escape(part)
                   for i, part in enumerate(text.split('$')))

visible_caption = caption.replace(r'The four regions follow Sections~\ref{sec:distribution}--\ref{sec:joint}', 'The four regions correspond to methodology subsections B–E')
image_xml = '<img path="@./ccfa-workfiles/figures/aeromeanflow-framework/framework.png" width="1020" name="aeromeanflow_framework.png"/>'
english_xml = image_xml + '\n<p><b>Figure. </b>' + rich_math(visible_caption) + '</p>\n'
english_xml += '<p>图中 B–E 与方法部分的对应小节一致；候选网格、代价条和障碍场景均为示意。下附 PNG 原图与 PDF 排版文件（PDF 内为位图）。</p>\n'
english_xml += '<figure view-type="Card"><source path="@./ccfa-workfiles/figures/aeromeanflow-framework/framework.pdf" name="aeromeanflow_framework.pdf"/></figure>\n'
english_xml += '<figure view-type="Card"><source path="@./ccfa-workfiles/figures/aeromeanflow-framework/framework.png" name="aeromeanflow_framework.png"/></figure>\n'
(ROOT / 'source/framework-insertion.xml').write_text(english_xml)

chinese_caption = r'''图 2　AeroMeanFlow 总体框架。图中 B–E 与方法部分的对应小节一致：B 为一步条件终端分布学习，包含条件编码、一步终端生成以及基于质量感知参考样本的 MeanFlow 监督；C 为预算感知的谐波候选集优化，在各方向原语内部对重建轨迹进行秩加权优化；D 为决策对齐的候选代价学习，在全部 $PK$ 个候选上进行总代价和安全代价回归及排序监督；E 为联合训练与在线规划，将三项损失联合优化，并在部署时根据预测总代价选择终端，经五次多项式重建后交由控制器执行。ESDF 和辅助安全代价头仅用于训练；共享 $g_\theta$ 包含骨干网络与终端头；$\mathrm{sg}$ 表示停止梯度。候选网格、代价条和空间场景均为示意。'''
chinese_caption = chinese_caption.replace('\\\\', '\\')
(ROOT / 'source/chinese-framework-insertion.xml').write_text(image_xml + '\n<p><em>' + rich_math(chinese_caption) + '</em></p>\n')

spec = json.loads((ROOT / 'spec.json').read_text())
spec.update({
    'source_revision': 390,
    'user_direction': 'Match the visual style reference while organizing the figure around the exact methodology subsections B–E.',
    'image_edit_source': str(SOURCE),
    'layout': 'Large left B panel with one-step generation and a MeanFlow-training inset; right C and D panels; full-width E joint-training and deployment panel.',
    'caption': caption,
    'pixel_dimensions': list(Image.open(ROOT / 'framework.png').size),
    'section_mapping': {
        'B': {'title': 'One-Step Conditional Terminal Distribution Learning', 'latex_label': 'sec:distribution'},
        'C': {'title': 'Budget-Aware Harmonic Candidate-Set Optimization', 'latex_label': 'sec:harmonic'},
        'D': {'title': 'Decision-Aligned Candidate Cost Learning', 'latex_label': 'sec:cost-prediction'},
        'E': {'title': 'Joint Training and Online Planning', 'latex_label': 'sec:joint'},
    },
    'scientific_checks': [
        'B groups conditional generation and MeanFlow supervision under the exact source subsection title.',
        'Inference Gaussian noise and time embedding separately enter the shared backbone.',
        'MeanFlow uses independent reference/noise interpolation; random time and condition enter shared g_theta.',
        'C uses differentiable reconstruction and ESDF-derived safety costs; harmonic rank weighting is within each primitive.',
        'Green trajectory-cost gradients return from L_harm to the shared backbone.',
        'D receives detached true total/safety costs and direct predicted costs; regression and ranking cover all PK candidates.',
        'E contains the weighted sum of the three losses and the online inference-selection-reconstruction-control chain.',
        'Online argmin returns (j*,k*), followed by the selected terminal yhat* and quintic reconstruction.',
        'ESDF and auxiliary safety head are explicitly training-only.',
        'All diagrams and bars are schematic; no empirical results were fabricated.'
    ],
    'remote_verified': False,
    'pdf_preview_checked': False,
    'figure_status': 'Section-aligned figure locally accepted; remote replacement pending.'
})
(ROOT / 'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')
print('Packaged section-aligned image, captions, Overview LaTeX and Feishu XML.')
