from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "AERO_Flow_项目思路与训练入口总览.docx"

BLACK = "000000"
DARK_BLUE = "17365D"
MID_BLUE = "DCE6F1"
PALE_BLUE = "F3F7FB"
LIGHT_GRAY = "F2F2F2"
BORDER = "D9D9D9"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, color=BORDER, size="6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), size)
        el.set(qn("w:color"), color)


def set_cell_margins(cell, top=100, start=110, bottom=100, end=110):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn("w:" + m))
        if node is None:
            node = OxmlElement("w:" + m)
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_keep_with_next(paragraph, value=True):
    p_pr = paragraph._p.get_or_add_pPr()
    keep = p_pr.find(qn("w:keepNext"))
    if keep is None:
        keep = OxmlElement("w:keepNext")
        p_pr.append(keep)
    keep.set(qn("w:val"), "1" if value else "0")


def set_cjk_font(run, name="Noto Sans CJK SC"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])


def add_paragraph(doc, text="", style=None, bold_lead=None, align=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if bold_lead and text.startswith(bold_lead):
        r1 = p.add_run(bold_lead)
        r1.bold = True
        set_cjk_font(r1)
        r2 = p.add_run(text[len(bold_lead):])
        set_cjk_font(r2)
    else:
        r = p.add_run(text)
        set_cjk_font(r)
    return p


def add_code(doc, lines):
    for line in lines:
        p = doc.add_paragraph(style="Code")
        r = p.add_run(line)
        set_cjk_font(r, "DejaVu Sans Mono")


def add_bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    r = p.add_run(text)
    set_cjk_font(r)
    return p


def add_number(doc, text):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(text)
    set_cjk_font(r)
    return p


def add_table(doc, headers, rows, widths=None, alignments=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.alignment = 1
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header in enumerate(headers):
        cell = hdr.cells[i]
        if widths:
            cell.width = Inches(widths[i])
        set_cell_shading(cell, DARK_BLUE)
        set_cell_border(cell)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(header)
        r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        r.font.size = Pt(9.2)
        set_cjk_font(r)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(values):
            cell = cells[i]
            if widths:
                cell.width = Inches(widths[i])
            if row_index % 2 == 1:
                set_cell_shading(cell, PALE_BLUE)
            set_cell_border(cell)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = alignments[i] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            r.font.size = Pt(9.1)
            set_cjk_font(r)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    set_keep_with_next(p)
    for run in p.runs:
        set_cjk_font(run)
    return p


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.68)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Noto Sans CJK SC"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    title = styles["Title"]
    title.font.name = "Noto Sans CJK SC"
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    title.font.size = Pt(28)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.space_after = Pt(16)

    for name, size, before, after in (
        ("Heading 1", 17, 16, 8),
        ("Heading 2", 13, 12, 5),
        ("Heading 3", 11.5, 9, 4),
    ):
        style = styles[name]
        style.font.name = "Noto Sans CJK SC"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Bullet 2", "List Number"):
        style = styles[name]
        style.font.name = "Noto Sans CJK SC"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
        style.font.size = Pt(10.5)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.line_spacing = 1.15

    if "Code" not in styles:
        code = styles.add_style("Code", 1)
    else:
        code = styles["Code"]
    code.font.name = "DejaVu Sans Mono"
    code._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    code.font.size = Pt(8.8)
    code.font.color.rgb = RGBColor(32, 32, 32)
    code.paragraph_format.left_indent = Inches(0.22)
    code.paragraph_format.space_after = Pt(1)
    code.paragraph_format.line_spacing = 1.05
    p_pr = code.element.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_GRAY)
    p_pr.append(shd)

    for sec in doc.sections:
        header = sec.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = header.add_run("AERO Flow 技术总览")
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(100, 100, 100)
        set_cjk_font(r)
        add_page_number(sec.footer.paragraphs[0])


def build_document():
    doc = Document()
    configure_document(doc)
    doc.core_properties.title = "AERO Flow 项目思路与训练入口总览"
    doc.core_properties.subject = "AERO Flow 从确定性规划到多模态候选生成与代价选择的完整技术梳理"
    doc.core_properties.author = "AERO Flow Project"

    # Cover
    doc.add_paragraph().paragraph_format.space_after = Pt(38)
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = title.add_run("AERO Flow 项目思路与训练入口总览")
    set_cjk_font(r)
    p = add_paragraph(doc, "从确定性 AERO 到条件多模态终端状态生成与候选选择", align=WD_ALIGN_PARAGRAPH.LEFT)
    p.runs[0].font.size = Pt(15)
    p.runs[0].font.color.rgb = RGBColor(58, 79, 104)
    p.paragraph_format.space_after = Pt(28)
    add_paragraph(doc, "当前状态  Phase 10 离线集成评估完成")
    add_paragraph(doc, "项目根目录  /home/zp/AERO/AERO_FLOW/AERO_1")
    add_paragraph(doc, "整理日期  2026 年 9 月 7 日")
    doc.add_paragraph().paragraph_format.space_after = Pt(54)
    p = add_paragraph(doc, "本文档说明项目为什么这样设计、每个阶段解决什么问题、正式训练入口在哪里、checkpoint 如何依赖，以及当前结果允许我们得出什么结论。本文档不改变任何训练逻辑。")
    p.runs[0].font.size = Pt(11.5)
    p.paragraph_format.line_spacing = 1.45
    doc.add_page_break()

    add_heading(doc, "阅读结论", 1)
    add_paragraph(doc, "项目没有一个单独的端到端训练入口。当前实现采用分阶段训练：先固定 AERO 表征和真实轨迹代价，离线构建 Target V2 教师分布，再训练 Flow 生成器，随后做弱规划微调，最后单独训练 Candidate CostHead。Phase 10 只做冻结模型的离线集成评估。", bold_lead="项目没有一个单独的端到端训练入口。")
    add_paragraph(doc, "研究主线仍与最初目标一致：每个 primitive 学习一个由 observation 条件化的多模态终端状态分布；Flow 从该分布采样多个候选；代价评估器在候选中选择轨迹。当前主要瓶颈已经从候选生成转移到安全代价排序。")
    add_heading(doc, "文档结构", 2)
    for item in (
        "研究目标和边界",
        "端到端架构与张量契约",
        "核心代码文件",
        "Phase 1 到 Phase 10 的演进",
        "正式训练入口和 checkpoint 依赖",
        "在线推理链路",
        "当前结果、结论与尚未完成的工作",
    ):
        add_bullet(doc, item)

    add_heading(doc, "1 研究目标和方法边界", 1)
    add_heading(doc, "1.1 最初目标", 2)
    add_paragraph(doc, "原始 AERO 对每个 primitive 给出单个确定性终端状态。AERO Flow 的目标不是取消 primitive，也不是直接用 Flow 输出整条轨迹，而是在每个 primitive 内学习条件多模态终端状态分布。")
    add_code(doc, [
        "p_theta(x | observation, primitive)  ~=  q_V2(x)",
        "Flow samples  ->  candidate costs  ->  argmin  ->  Poly5 trajectory",
    ])
    add_paragraph(doc, "这里的 x 是 9 维终端状态参数。一个 observation 有 15 个 primitive；推理时每个 primitive 采样 K 个候选，因此 K=8 时总共有 120 个候选。")
    add_heading(doc, "1.2 保持不变的基础", 2)
    for item in (
        "保留 AERO 的深度图和状态表征，以及 3 x 5 的 15 个 primitive 空间结构。",
        "继续复用 StateTransform、Poly5 求解器和原有 safe、smooth、goal 真实代价。",
        "教师构建、Flow 训练、CostHead 训练相互分离，避免同时变化导致无法定位问题。",
        "ESDF 只用于离线教师、训练监督和评估；当前在线 Flow 与 CostHead 不读取 ESDF。",
    ):
        add_bullet(doc, item)
    add_heading(doc, "1.3 当前没有做的事情", 2)
    for item in (
        "没有训练一个端到端的 Depth 到轨迹联合网络。",
        "没有让 Flow 在运行时执行代价优化；Flow 只采样已经学到的教师分布。",
        "没有把 Phase 10 路径正式接入 ROS、Gazebo 或真实无人机控制循环。",
        "没有证明离线 true cost 的改进必然转化为闭环碰撞率改进。",
    ):
        add_bullet(doc, item)

    add_heading(doc, "2 端到端架构", 1)
    add_table(doc,
        ["阶段", "输入", "输出", "职责"],
        [
            ("AERO 表征", "Depth 和 State", "condition  [B,73,3,5]", "提取视觉和飞行状态条件"),
            ("Primitive token", "condition", "[B,15,73]", "一个网格 token 对应一个 primitive"),
            ("Flow Head", "token、primitive、noise", "raw candidates  [B,15,K,9]", "采样多模态终端状态"),
            ("StateTransform", "normalized 9D", "body endstate  [B,15,K,9]", "转换位置、速度和加速度"),
            ("Candidate CostHead", "token、candidate、geometry", "predicted cost  [B,15,K]", "预测并排序候选代价"),
            ("选择策略", "15 x K costs", "selected terminal  [B,9]", "全局选择、可选过滤和回退"),
            ("Poly5", "selected terminal", "continuous trajectory", "生成可执行五次多项式轨迹"),
        ],
        widths=[1.05, 1.4, 1.85, 2.55],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )
    add_heading(doc, "2.1 输入与条件表征", 2)
    add_code(doc, [
        "depth [B,1,96,160]  ->  image backbone [B,64,3,5]",
        "state [B,9]         ->  prepared state [B,9,3,5]",
        "fusion MoE          ->  condition [B,73,3,5]",
        "row-major tokens    ->  [B,15,73]",
    ])
    add_paragraph(doc, "每个 3 x 5 网格位置与一个 lattice primitive 对应。Flow 不共享一个无条件输出，而是同时受到 observation token、primitive embedding、primitive geometry 和时间 t 的条件约束。")
    add_heading(doc, "2.2 Flow 的 9 维状态", 2)
    add_table(doc,
        ["维度", "Normalized 含义", "物理转换"],
        [
            ("0 到 1", "delta yaw 和 delta pitch", "在 primitive anchor 角度上增加偏移，最大约正负 15 度"),
            ("2", "radius", "radius = (radius_norm + 1) x radio_range，当前 radio_range 为 5 m"),
            ("3 到 5", "primitive-local velocity", "乘 vel_max=6 m/s，再旋转到 body frame"),
            ("6 到 8", "primitive-local acceleration", "乘 acc_max=6 m/s2，再旋转到 body frame"),
        ],
        widths=[0.9, 2.2, 3.75],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )
    add_heading(doc, "2.3 真实轨迹代价", 2)
    add_paragraph(doc, "终端状态经 Poly5 转换为轨迹后，由 YOPOLoss 计算真实代价。当前权重为：")
    add_code(doc, ["J = 0.6 J_safe + 0.0013 J_smooth + 0.1 J_goal"])
    add_paragraph(doc, "这些权重和 SafetyLoss 在 Target V2、Phase 8、Phase 9 和 Phase 10 中保持一致。这样不同阶段使用的是同一套代价语义。")

    add_heading(doc, "3 核心代码文件", 1)
    add_table(doc,
        ["职责", "文件", "说明"],
        [
            ("总网络", "policy/yopo_network_moe.py", "YopoNetworkMoEV2；组装 AERO、Flow 和 CostHead"),
            ("视觉主干", "policy/models/backbone.py", "深度图特征"),
            ("MoE 融合", "policy/models/moe_head.py", "图像和状态条件融合"),
            ("确定性 AERO Head", "policy/models/head.py", "原始每 primitive 单终端状态和 score"),
            ("Flow Head", "policy/models/flow_head.py", "条件向量场和 Euler 采样"),
            ("CostHead", "policy/models/candidate_cost_head.py", "候选代价和 feasibility logit"),
            ("坐标转换", "policy/state_transform.py", "normalized 参数到 body terminal state"),
            ("Primitive", "policy/primitive.py", "15 个 lattice primitive 几何"),
            ("Poly5", "policy/poly_solver.py", "终端边界条件到连续轨迹"),
            ("真实代价", "loss/loss_function.py", "YOPOLoss 总入口"),
            ("Safety", "loss/safety_loss.py", "轨迹 ESDF 安全代价"),
            ("数据集", "policy/yopo_dataset.py", "原始 observation 数据"),
            ("V2 Cache Dataset", "policy/flow_v2_dataset.py", "读取全量 Target V2 cache"),
            ("Target V2", "policy/flow_targets_v2.py", "教师候选筛选、质量门和权重"),
            ("在线选择", "policy/generate_then_select.py", "冻结 Flow 和 CostHead 的候选选择"),
        ],
        widths=[1.18, 2.55, 3.12],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_heading(doc, "4 分阶段演进", 1)
    add_heading(doc, "4.1 Phase 1 到 Phase 4 结构与 shape 验证", 2)
    add_paragraph(doc, "这一阶段只建立 Flow Head、Candidate CostHead、StateTransform 扩展和网络分派。验证 train K=4、eval K=8、primitive 顺序、坐标转换、随机噪声可复现、梯度路径以及原 AERO 回归兼容。此时没有训练收敛结论。")
    add_paragraph(doc, "报告：docs/Flow_Phase1_4.md")

    add_heading(doc, "4.2 Phase 5 到 Phase 7 初版教师和 Flow smoke", 2)
    add_paragraph(doc, "使用 frozen AERO、anchor 和 Sobol proposal 生成小规模目标 cache，复用原 YOPOLoss 计算真实代价，并完成 weighted target sampling 和纯 Flow Matching smoke training。这一步证明数据、坐标、代价和优化链路能够跑通。")
    add_paragraph(doc, "早期入口 train_yopo.py --use_flow_matching 和 policy/flow_trainer.py 只用于旧版 smoke，不是当前正式 Flow V2 训练入口。")

    add_heading(doc, "4.3 Phase 7.5 到 Phase 7.10A 教师诊断与 Target V2", 2)
    add_paragraph(doc, "这一段工作的核心不是继续修改 Flow，而是确认老师教了什么。诊断覆盖 Flow 分布、tiny-set overfit、target 权重、proposal 搜索能力、cost 稳定性、质量门和数值边界。随后冻结 Target V2 规则并生成完整 cache。")
    add_paragraph(doc, "正式 Target V2 cache 包含 360,000 个 train observations 和 40,000 个 val observations，共 400,000 个 observations；每个 observation 有 15 个 primitive，每个 primitive 保存多条目标、权重和有效 mask。")
    add_paragraph(doc, "正式生成入口：data_process/build_flow_targets_v2_full.py")

    add_heading(doc, "4.4 Phase 7.10C Fresh Flow V2", 2)
    add_paragraph(doc, "从预训练 AERO 表征和随机初始化 Flow Head 开始，在完整 Target V2 上进行纯 L_FM 训练。AERO、确定性 head 和 CostHead 冻结。该阶段避免继承 V1 Flow 状态，从而单独检验 V2 teacher 是否可学。")
    add_code(doc, [
        "x_t = (1 - t) x_0 + t x_1",
        "v_target = x_1 - x_0",
        "L_FM = mean squared error between v_theta and v_target",
    ])
    add_paragraph(doc, "正式输出：outputs/flow_phase7_10C/flow_fresh_best.pt；后续记录显示采用的来源进度为 update 56000。")

    add_heading(doc, "4.5 Phase 8 弱规划微调", 2)
    add_paragraph(doc, "Phase 8 从 Phase 7.10C checkpoint 继续，只训练 Flow Head。它保留 Flow Matching，并加入权重很小的可微规划项：")
    add_code(doc, ["L = L_FM + 0.01 L_plan"])
    add_paragraph(doc, "L_plan 对每个 primitive 的 K=4 候选使用 detached SoftMin true planning cost。目标是轻微提升候选质量，同时避免强行把多模态分布压成单个最低代价点。学习率为 3e-4，训练 3 epochs、16,875 updates。")
    add_paragraph(doc, "正式输出：outputs/flow_phase8_plan/flow_plan_best.pt；最终采用 update 15000。")

    add_heading(doc, "4.6 Phase 9 Candidate CostHead", 2)
    add_paragraph(doc, "Phase 9 冻结 AERO 和 Flow，只随机初始化并训练 Candidate CostHead。Flow 生成候选，YOPOLoss 和 ESDF 产生真实候选代价，CostHead 同时学习数值回归和候选排序。")
    add_code(doc, [
        "L_costhead = SmoothL1(predicted total cost, true total cost)",
        "             + 0.1 x global listwise ranking loss",
        "selection regret = J_selected - J_oracle",
    ])
    add_paragraph(doc, "checkpoint 按 validation selection regret 选择，而不是按 validation MSE。训练 5 epochs、28,125 updates；正式输出 outputs/flow_phase9_cost/cost_head_best.pt，最终采用 update 27000。")

    add_heading(doc, "4.7 Phase 10 离线生成与选择集成", 2)
    add_paragraph(doc, "Phase 10 不训练网络。它冻结 Phase 8 Flow 和 Phase 9 CostHead，对相同候选集合比较三种在线可实现策略，并在做完选择以后才使用 ESDF 计算离线真实指标。")
    add_table(doc,
        ["策略", "选择逻辑", "定位"],
        [
            ("Policy A", "CostHead 直接在 120 个候选中全局 argmin", "纯学习选择器"),
            ("Policy B", "拒绝 raw normalized OOR 候选后 argmin", "边界过滤"),
            ("Policy C", "Policy B 无有效候选时回退确定性 AERO", "过滤加回退"),
        ],
        widths=[1.0, 3.9, 1.95],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
    )

    add_heading(doc, "5 正式训练入口", 1)
    add_paragraph(doc, "如果从已有 AERO checkpoint 重新执行当前完整流水线，入口顺序如下。已有输出目录包含正式结果，重跑前必须使用新的 output directory 或明确处理脚本的防覆盖检查。")
    add_table(doc,
        ["顺序", "入口", "训练内容", "正式产物"],
        [
            ("0", "train_yopo.py", "原始 AERO；当前流水线通常直接复用已有 checkpoint", "saved/YopoDROMoE_27/epoch150.pth"),
            ("1", "data_process/build_flow_targets_v2_full.py", "不训练；生成完整教师 cache", "flow_targets_v2_full"),
            ("2", "train_flow_v2_full.py --fresh", "Fresh Flow，纯 L_FM", "flow_phase7_10C/flow_fresh_best.pt"),
            ("3", "train_flow_v2_plan.py --fresh", "Flow 弱规划微调", "flow_phase8_plan/flow_plan_best.pt"),
            ("4", "train_candidate_cost.py --fresh", "Candidate CostHead", "flow_phase9_cost/cost_head_best.pt"),
            ("5", "run_phase10_integration.py", "不训练；冻结模型离线评估", "flow_phase10_integration"),
        ],
        widths=[0.55, 2.55, 1.65, 2.1],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )
    add_heading(doc, "5.1 命令参考", 2)
    add_code(doc, [
        "python data_process/build_flow_targets_v2_full.py --resume",
        "python train_flow_v2_full.py --fresh",
        "python train_flow_v2_plan.py --fresh",
        "python train_candidate_cost.py --fresh",
        "python run_phase10_integration.py",
    ])
    add_paragraph(doc, "第一条命令中的 --resume 用于完整 cache 的断点续建；若从零生成，应根据目标目录是否存在选择是否携带该参数。后四个正式脚本默认使用 cuda:0 和约定的 checkpoint/cache 路径。")
    add_heading(doc, "5.2 冻结关系", 2)
    add_table(doc,
        ["阶段", "冻结", "训练"],
        [
            ("Fresh Flow V2", "AERO、deterministic head、CostHead", "Flow Head"),
            ("Phase 8", "AERO、deterministic head、CostHead", "Flow Head"),
            ("Phase 9", "AERO、deterministic head、Flow Head", "Candidate CostHead"),
            ("Phase 10", "全部网络", "无"),
        ],
        widths=[1.55, 3.45, 1.85],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
    )
    add_heading(doc, "5.3 为什么不做联合训练", 2)
    add_paragraph(doc, "阶段化训练使故障归因保持清晰。若 Flow 分布错误，可以区分 teacher、Flow Matching 或规划微调；若最终选择错误，可以单独分析 CostHead，而不需要怀疑候选生成器也同时变化。现阶段没有证据支持立即改成端到端联合优化。")

    add_heading(doc, "6 Checkpoint 和数据依赖", 1)
    add_code(doc, [
        "saved/YopoDROMoE_27/epoch150.pth",
        "  -> build_flow_targets_v2_full.py",
        "  -> flow_targets_v2_full/",
        "  -> train_flow_v2_full.py",
        "  -> outputs/flow_phase7_10C/flow_fresh_best.pt",
        "  -> train_flow_v2_plan.py",
        "  -> outputs/flow_phase8_plan/flow_plan_best.pt",
        "  -> train_candidate_cost.py",
        "  -> outputs/flow_phase9_cost/cost_head_best.pt",
        "  -> run_phase10_integration.py",
        "  -> outputs/flow_phase10_integration/",
    ])
    add_paragraph(doc, "这条链路说明 Phase 8 和 Phase 9 是两个独立训练作业。Phase 9 checkpoint 已包含加载后的冻结 Flow 状态和训练后的 CostHead 状态，但其研究语义仍然是只训练选择器。")

    add_heading(doc, "7 在线推理链路", 1)
    add_number(doc, "读取 depth [B,1,96,160] 和物理 state [B,9]。")
    add_number(doc, "冻结 AERO 提取 condition [B,73,3,5]，并保留确定性 AERO 输出作为 baseline 或 fallback。")
    add_number(doc, "冻结 Flow 从高斯噪声出发，执行 4 步 Euler 积分，生成 [B,15,8,9] raw normalized candidates。")
    add_number(doc, "根据策略执行 projection 或 raw OOR 过滤。")
    add_number(doc, "冻结 Candidate CostHead 为 120 个候选预测代价。")
    add_number(doc, "在 15 x 8 范围内全局 argmin，得到一个 selected terminal state。")
    add_number(doc, "StateTransform 将其转换到 body frame，Poly5 生成连续轨迹。")
    add_paragraph(doc, "当前完整的生成与选择实现位于 policy/generate_then_select.py。原 YopoNetworkMoEV2.inference 和既有 ROS 节点尚未正式改造成这条 Phase 10 路径，因此当前不能把离线脚本等同于部署完成。")

    add_heading(doc, "8 当前实验结果", 1)
    add_paragraph(doc, "Phase 10 validation 使用 200 个固定 observations，每个 observation 评估 15 x 8 共 120 个 Flow 候选。")
    add_table(doc,
        ["指标", "Policy A", "Policy B 和 C", "解释"],
        [
            ("Mean J selected", "1.761533", "1.766054", "越低越好"),
            ("Mean J oracle", "1.563256", "1.563256", "同一候选池的真实最优"),
            ("Mean selection regret", "0.198277", "0.202798", "选择器与 oracle 的差距"),
            ("Mean gain vs AERO", "0.161045", "0.156524", "正值表示优于确定性 AERO"),
            ("Better than AERO", "64.0%", "61.0%", "样本级真实代价改善比例"),
            ("Selected safety gap", "0.184362", "0.182486", "安全项贡献的 regret"),
            ("Fallback ratio", "0%", "0%", "评估样本均有可用 Flow 候选"),
        ],
        widths=[1.55, 1.15, 1.35, 2.8],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )
    add_paragraph(doc, "OOR filter 将 mean regret 增加约 0.004521，只把 safety gap 降低约 0.001876。因此单独依赖 raw normalized 边界过滤没有解决主要安全排序问题。Policy A 在当前离线数据上优于 B 和 C，但这不等于 Policy A 已满足闭环安全要求。")
    add_paragraph(doc, "Phase 10 测得端到端在线路径 P95 延迟约 2.892 ms，说明计算开销不是当前首要瓶颈。当前 regret 中约 90% 来自 safety 分量；cave 和 forest 是较弱环境。")

    add_heading(doc, "9 当前判断", 1)
    add_heading(doc, "9.1 已经得到支持的结论", 2)
    for item in (
        "Target V2 能提供质量受约束且保持多样性的教师分布。",
        "Fresh Flow 能在完整 V2 teacher 上训练，并形成可用于候选生成的正式 checkpoint。",
        "弱 L_plan 没有替代 Flow Matching，而是在保持生成建模主线的前提下改善候选质量。",
        "CostHead 选择出的候选平均优于确定性 AERO，证明 generate then select 主线具有价值。",
        "当前不足主要发生在候选安全代价排序，而不是缺少候选或推理延迟过高。",
    ):
        add_bullet(doc, item)
    add_heading(doc, "9.2 不能过度解释的结论", 2)
    for item in (
        "离线 true cost 降低不等于真实碰撞率已经降低。",
        "OOR candidate 不自动等于不安全；in-range candidate 也不自动安全。",
        "Phase 10 的 200 个 validation observations 适合回归比较，但不能替代完整闭环评估。",
        "CostHead 当前主要监督总 cost；组件结构存在不代表 safety 分量已经得到充分独立监督。",
    ):
        add_bullet(doc, item)
    add_heading(doc, "9.3 下一步边界", 2)
    add_paragraph(doc, "在进入 ROS 或闭环仿真前，模型侧最合理的下一问题是 Safety-aware CostHead：是否能通过更明确的安全分量监督、排序或安全门降低 safety regret。这个方向应保持 Flow、Target V2 和真实 SafetyLoss 固定，从而验证改进是否确实来自选择器。")
    add_paragraph(doc, "只有当安全选择能力通过离线回归和受控闭环验证后，才应把 generate_then_select 接入现有 ROS 推理节点。")

    add_heading(doc, "10 配置和维护注意事项", 1)
    for item in (
        "config/traj_opt.yaml 中 use_flow_matching 默认仍为 false，用于保持旧 AERO 入口兼容；正式 V2 脚本会显式构造 Flow 路径。",
        "配置中的旧 flow cache 路径和 train_yopo.py 的 Flow smoke 参数不代表当前正式全量训练设置。",
        "继续实验时应记录 AERO、Target V2 manifest、Flow 和 CostHead 的 SHA256，避免 checkpoint 混用。",
        "不要从 flow_phase8_plan/flow_plan_000000.pt 判断训练质量；该文件是起点或恢复节点。正式下游使用 flow_plan_best.pt。",
        "checkpoint 选择必须匹配阶段目标：Flow 看拟合与分布诊断，CostHead 看 selection regret，最终系统看真实 selected cost 和安全指标。",
    ):
        add_bullet(doc, item)

    add_heading(doc, "附录 A 报告索引", 1)
    add_table(doc,
        ["阶段", "报告"],
        [
            ("Phase 1 到 4", "docs/Flow_Phase1_4.md"),
            ("Phase 5 到 7", "docs/Flow_Phase5_7.md"),
            ("Phase 7.5", "docs/Flow_Phase7_5.md"),
            ("Phase 7.6", "docs/Flow_Phase7_6.md"),
            ("Phase 7.7", "docs/Flow_Phase7_7.md"),
            ("Phase 7.8", "docs/Flow_Phase7_8.md"),
            ("Phase 7.9", "docs/Flow_Phase7_9.md"),
            ("Phase 7.10A", "docs/Flow_Phase7_10A.md、Flow_Phase7_10A_R.md、Flow_Phase7_10A_R2.md"),
            ("Phase 7.10B", "docs/Flow_Phase7_10B.md"),
            ("Phase 7.10C", "docs/Flow_Phase7_10C.md"),
            ("Phase 8", "docs/Flow_Phase8.md、Flow_Phase8_Implementation.md"),
            ("Phase 9", "docs/Flow_Phase9.md、Flow_Phase9_Implementation.md"),
            ("Phase 10", "docs/Flow_Phase10.md"),
        ],
        widths=[1.4, 5.45],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )
    add_heading(doc, "附录 B 最重要的结果文件", 1)
    for item in (
        "outputs/flow_phase8_plan/run_summary.json",
        "outputs/flow_phase9_cost/run_summary.json",
        "outputs/flow_phase9_cost/selection_metrics.json",
        "outputs/flow_phase10_integration/integration_metrics.json",
        "outputs/flow_phase10_integration/policy_comparison.json",
        "outputs/flow_phase10_integration/environment_metrics.json",
        "outputs/flow_phase10_integration/latency_metrics.json",
    ):
        add_bullet(doc, item)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
