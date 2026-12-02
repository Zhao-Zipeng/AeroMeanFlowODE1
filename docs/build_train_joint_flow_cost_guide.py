from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "train_joint_flow_cost_代码详解.docx"

BODY_FONT = "Noto Sans CJK SC"
MONO_FONT = "Noto Sans Mono CJK SC"
SERIF_FONT = "Noto Serif CJK SC"
NAVY = "1F4E78"
LIGHT_BLUE = "EAF2F8"
PALE_BLUE = "F5F9FC"
LIGHT_GRAY = "F2F2F2"
BORDER = "D9D9D9"


def set_run_font(run, name=BODY_FONT, size=10.8, bold=None, color="000000"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    fonts = run._element.get_or_add_rPr().get_or_add_rFonts()
    fonts.set(qn("w:ascii"), name)
    fonts.set(qn("w:hAnsi"), name)
    fonts.set(qn("w:eastAsia"), name)
    return run


def shade(element, fill):
    properties = element.get_or_add_tcPr() if hasattr(element, "get_or_add_tcPr") else element.get_or_add_pPr()
    item = properties.find(qn("w:shd"))
    if item is None:
        item = OxmlElement("w:shd")
        properties.append(item)
    item.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color=BORDER, size="6"):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:color"), color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    marker = OxmlElement("w:tblHeader")
    marker.set(qn("w:val"), "true")
    tr_pr.append(marker)


def set_keep_with_next(paragraph, value=True):
    p_pr = paragraph._p.get_or_add_pPr()
    keep = p_pr.find(qn("w:keepNext"))
    if value and keep is None:
        p_pr.append(OxmlElement("w:keepNext"))
    elif not value and keep is not None:
        p_pr.remove(keep)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9, color="666666")
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    value = OxmlElement("w:t")
    value.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, separate, value, end))
    tail = paragraph.add_run(" 页")
    set_run_font(tail, size=9, color="666666")


def add_inline(paragraph, text, size=10.8, bold=False):
    parts = text.split("`")
    for index, part in enumerate(parts):
        if not part:
            continue
        if index % 2:
            run = paragraph.add_run(part)
            set_run_font(run, MONO_FONT, 9.5, bold=False, color="163A5F")
        else:
            run = paragraph.add_run(part)
            set_run_font(run, BODY_FONT, size, bold=bold)
    return paragraph


def add_body(doc, text="", bold_lead=None, keep=False):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.line_spacing = 1.25
    if bold_lead:
        run = paragraph.add_run(bold_lead)
        set_run_font(run, BODY_FONT, 10.8, bold=True)
    add_inline(paragraph, text)
    if keep:
        set_keep_with_next(paragraph)
    return paragraph


def add_bullet(doc, text, level=0):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    paragraph = doc.add_paragraph(style=style)
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.line_spacing = 1.18
    add_inline(paragraph, text, size=10.4)
    return paragraph


def add_number(doc, text, number):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.22)
    paragraph.paragraph_format.first_line_indent = Inches(-0.22)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.2
    run = paragraph.add_run(f"{number}.  ")
    set_run_font(run, BODY_FONT, 10.5)
    add_inline(paragraph, text, size=10.5)
    return paragraph


def add_code(doc, text, size=8.8):
    paragraph = doc.add_paragraph()
    paragraph.style = doc.styles["Code Block"]
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.05
    shade(paragraph._p, LIGHT_GRAY)
    for index, line in enumerate(text.splitlines()):
        if index:
            paragraph.add_run().add_break()
        set_run_font(paragraph.add_run(line), MONO_FONT, size, color="222222")
    return paragraph


def add_equation(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(7)
    run = paragraph.add_run(text)
    set_run_font(run, "Cambria Math", 11.5)
    return paragraph


def add_heading(doc, text, level=1):
    paragraph = doc.add_heading(text, level=level)
    set_keep_with_next(paragraph)
    return paragraph


def add_table(doc, headers, rows, widths=None, font_size=9.2):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header = table.rows[0]
    set_repeat_table_header(header)
    for index, value in enumerate(headers):
        cell = header.cells[index]
        shade(cell._tc, NAVY)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        set_run_font(p.add_run(str(value)), BODY_FONT, font_size, bold=True, color="FFFFFF")
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for col_index, value in enumerate(values):
            cell = cells[col_index]
            if row_index % 2:
                shade(cell._tc, PALE_BLUE)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_index == 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_inline(p, str(value), size=font_size)
    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_source_ref(doc, path, lines, purpose):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run("代码位置  ")
    set_run_font(run, BODY_FONT, 9.2, bold=True, color="555555")
    set_run_font(p.add_run(f"{path}:{lines}"), MONO_FONT, 8.8, color="555555")
    set_run_font(p.add_run(f"  {purpose}"), BODY_FONT, 9.2, color="555555")


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.8)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(5)

    title = doc.styles["Title"]
    title.font.name = SERIF_FONT
    title.font.size = Pt(25)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title._element.rPr.rFonts.set(qn("w:eastAsia"), SERIF_FONT)
    title_p_pr = title._element.get_or_add_pPr()
    title_border = title_p_pr.find(qn("w:pBdr"))
    if title_border is not None:
        title_p_pr.remove(title_border)

    for name, size, before, after in (
        ("Heading 1", 17, 14, 7),
        ("Heading 2", 13.5, 11, 5),
        ("Heading 3", 11.2, 8, 4),
    ):
        style = doc.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    code = doc.styles.add_style("Code Block", 1)
    code.font.name = MONO_FONT
    code.font.size = Pt(8.8)
    code._element.rPr.rFonts.set(qn("w:eastAsia"), MONO_FONT)
    code.paragraph_format.left_indent = Inches(0.16)
    code.paragraph_format.right_indent = Inches(0.16)

    footer = section.footer
    p = footer.paragraphs[0]
    p.text = ""
    add_page_number(p)


def build():
    doc = Document()
    configure_document(doc)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_run_font(title.add_run("train joint flow cost 代码详解与训练阅读手册"), SERIF_FONT, 25, True)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_before = Pt(12)
    subtitle.paragraph_format.space_after = Pt(18)
    set_run_font(subtitle.add_run("从训练入口到两条独立梯度路径的逐层解析"), BODY_FONT, 13, True, "333333")

    add_body(doc, "本文面向需要亲自维护 AERO Flow 训练代码的开发者。阅读目标不是记住每个函数，而是建立一条稳定的心智链路：数据从哪里来，哪些网络产生条件特征，Flow 学什么，CostHead 学什么，真实代价如何进入监督，以及最终用什么指标决定保存哪个 checkpoint。")
    add_body(doc, "核心结论是：`train_joint_flow_cost.py` 并没有把 Flow loss 和 CostHead loss 相加后做一次联合反向传播。它在同一个 batch 内执行两个顺序更新，并用 `torch.no_grad()` 和 `detach()` 隔离计算图。AERO 表征保持冻结，Target V2 只为 Flow Matching 提供 teacher 分布，CostHead 则学习当前 Flow 候选的真实规划代价与安全排序。")

    meta = doc.add_table(rows=4, cols=2)
    meta.alignment = WD_TABLE_ALIGNMENT.LEFT
    meta.autofit = False
    set_table_borders(meta)
    set_repeat_table_header(meta.rows[0])
    for row, pair in zip(meta.rows, (
        ("主入口", "train_joint_flow_cost.py"),
        ("训练阶段", "Phase 12 alternating Flow and CostHead"),
        ("代码基线", "当前工作区 2026 09 07"),
        ("正式运行", "16875 updates 1080000 samples"),
    )):
        for index, value in enumerate(pair):
            set_cell_margins(row.cells[index])
            if index == 0:
                shade(row.cells[index]._tc, LIGHT_BLUE)
            p = row.cells[index].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            set_run_font(p.add_run(value), MONO_FONT if index else BODY_FONT, 9.5, index == 0)
    for row in meta.rows:
        row.cells[0].width = Inches(1.25)
        row.cells[1].width = Inches(5.8)

    doc.add_page_break()

    add_heading(doc, "阅读导航", 1)
    for item in (
        "第一层 先建立全局心智模型",
        "第二层 从命令行入口进入 train 函数",
        "第三层 数据集与 Target V2 teacher",
        "第四层 模型加载与参数边界",
        "第五层 Flow 更新路径",
        "第六层 真实规划代价路径",
        "第七层 CostHead 更新路径",
        "第八层 主训练循环与时序",
        "第九层 固定诊断与最佳 checkpoint",
        "第十层 恢复训练与完整性审计",
        "第十一层 正式训练结果解释",
        "第十二层 建议的源码阅读顺序",
    ):
        add_bullet(doc, item)

    add_heading(doc, "第一层 先建立全局心智模型", 1)
    add_body(doc, "整个程序解决一个明确问题：在保留 AERO 感知表征和 Target V2 teacher 的前提下，让 Flow 候选分布与 CostHead 排序器适应彼此，同时阻止 CostHead 的预测误差穿过四步 Flow 积分反向影响 Flow。")
    add_code(doc, "Depth + physical state\n"
                  "        |\n"
                  "        v\n"
                  "Frozen AERO representation -> condition [B,73,3,5]\n"
                  "        |\n"
                  "        +--> Flow update: Target V2 -> L_FM + 0.01 * L_plan -> flow_head\n"
                  "        |\n"
                  "        +--> Cost update: current Flow samples -> true costs -> detached labels\n"
                  "                                      -> safety-aware loss -> candidate_cost_head")

    add_heading(doc, "三个角色", 2)
    add_table(doc, ["角色", "输入", "输出", "是否更新"], [
        ("AERO 表征", "depth 和 physical state", "每个 primitive 的条件特征", "否"),
        ("Flow Head", "条件特征 随机噪声 时间 primitive 几何", "每个 primitive 的多个终端状态候选", "是"),
        ("Candidate CostHead", "条件 token 候选参数 primitive 几何", "代价分量 可行性 logit 总预测代价", "是"),
    ], widths=[1.15, 2.05, 2.3, 0.85])

    add_heading(doc, "一个 batch 中发生什么", 2)
    for number, text in enumerate((
        "读取 observation 与它对应的 Target V2 多模态 teacher。",
        "冻结 AERO 提取 `condition`，用 teacher 计算 Flow Matching，再从 Flow 可微采样 K 等于 4 的候选并计算真实规划代价，只更新 Flow。",
        "重新冻结候选生成过程，使用刚更新后的 Flow 再采样 K 等于 4 的候选，计算真实代价并全部 detach，只更新 CostHead。",
        "每隔 2500 个 update，用固定 observation 和固定噪声重新生成 K 等于 8 的候选，比较当前模型与初始基线。",
    ), 1):
        add_number(doc, text, number)

    add_heading(doc, "关键张量形状", 2)
    add_table(doc, ["张量", "默认形状", "含义"], [
        ("depth", "[64 1 96 160]", "深度图 batch 具体通道以数据集为准"),
        ("state", "[64 9]", "机体系速度 加速度 目标向量"),
        ("condition", "[64 73 3 5]", "64 维图像特征加 9 维状态特征"),
        ("condition tokens", "[64 15 73]", "将 3 乘 5 primitive 网格展平"),
        ("Target V2 params", "[64 15 8 9]", "每个 primitive 最多 8 个 teacher 终端参数"),
        ("Flow FM sample x1", "[64 15 1 9]", "按 teacher 权重为每个 primitive 抽一个目标"),
        ("Flow planning candidates", "[64 15 4 9]", "Flow 更新时 K plan 等于 4"),
        ("Cost training candidates", "[64 15 4 9]", "CostHead 更新时 K train 等于 4"),
        ("Diagnostic candidates", "[N 15 8 9]", "固定诊断 K eval 等于 8"),
        ("true total cost", "[64 15 4]", "每个候选的真实加权规划代价"),
    ], widths=[1.65, 1.55, 3.25], font_size=8.9)

    add_heading(doc, "第二层 从命令行入口进入 train 函数", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "553 to 597", "参数定义和程序入口")
    add_code(doc, "if __name__ == '__main__':\n    train(parse_args())")
    add_body(doc, "程序从 `parse_args()` 读取命令行配置，然后直接进入 `train(args)`。因此阅读主流程时，先看参数默认值，再从 `train` 的第一行向下跟踪。")

    add_heading(doc, "默认启动命令", 2)
    add_code(doc, "python train_joint_flow_cost.py --fresh \\\n    --output-dir outputs/flow_phase12_joint")
    add_body(doc, "`--fresh` 表示从 Phase 8 Flow 与 Phase 11 CostHead 的正式最佳 checkpoint 重新开始交替训练。输出目录必须不存在；这是为了防止无意覆盖已有实验。`--resume` 与 `--fresh` 互斥。")

    add_heading(doc, "被锁定的实验条件", 2)
    add_table(doc, ["参数", "默认值", "代码约束", "作用"], [
        ("device", "cuda 0", "禁止 CPU", "正式训练要求真实 GPU"),
        ("batch size", "64", "只能 32 或 64", "控制每次 observation 数"),
        ("epochs", "3", "至少 1", "完整预算为 3 乘 5625"),
        ("K plan", "4", "必须为 4", "Flow 的规划候选数"),
        ("K train", "4", "必须为 4", "CostHead 训练候选数"),
        ("K eval", "8", "必须为 8", "固定诊断候选数"),
        ("Euler steps", "4", "必须为 4", "Flow ODE 的显式 Euler 步数"),
    ], widths=[1.1, 0.9, 1.25, 3.2], font_size=8.8)
    add_body(doc, "`max_updates` 是 smoke test 的调试上限。默认值 0 表示不截断，严格消费全部 epoch。正式运行共有 360000 个训练样本，batch size 为 64，因此每个 epoch 有 5625 个 update，三个 epoch 共 16875 个 update。")

    add_heading(doc, "随机数种子为何分开", 2)
    add_body(doc, "代码建立四组种子。全局 `seed` 控制 Python NumPy PyTorch 以及每个 epoch 的数据排列；`fm_seed` 控制 Flow Matching 的 teacher 抽样、x0 和时间 t；`plan_seed` 控制 Flow 规划正则的候选噪声；`candidate_seed` 控制 CostHead 训练候选。分开后，一个子路径的随机调用次数变化不会连带改变其他子路径。")

    add_heading(doc, "第三层 数据集与 Target V2 teacher", 1)
    add_source_ref(doc, "policy/flow_v2_dataset.py", "23 to 114", "完整 Target V2 数据集的只读桥接")
    add_body(doc, "`FullTargetV2Dataset` 将原始 AERO observation 与磁盘上的 V2 cache 逐样本对齐。训练 split 有 360000 条，验证 split 有 40000 条。每次 `__getitem__` 同时返回深度图、位姿、状态、地图标识和 Flow teacher。")

    add_heading(doc, "每次读取时的身份校验", 2)
    for text in (
        "`metadata.yaml` 必须声明 V2 版本、`R_max=8`、split 大小、质量门和 manifest 哈希。",
        "AERO checkpoint 的 SHA256 必须与构建 Target V2 时记录的 checkpoint 完全一致。",
        "cache 中的 `sample_id`、observation fingerprint、environment id 和 scene id 必须与原始 observation 一致。",
        "训练开始前后分别执行 `cache_inventory`，最终要求两份 inventory 相同，因此此程序不能改写 Target V2。",
    ):
        add_bullet(doc, text)

    add_heading(doc, "Target V2 在本程序中的唯一作用", 2)
    add_body(doc, "Target V2 只进入 `flow_matching_loss`。CostHead 的监督不是 Target V2 自带 cost，也不是 AERO score，而是当前 Flow 生成候选后，通过现有 `StateTransform` 和 `YOPOLoss` 在线计算出的真实规划代价。这个区分非常重要：teacher 规定 Flow 应该拟合怎样的终端状态分布，真实代价负责判断生成候选的规划质量。")
    add_table(doc, ["字段", "形状", "用途"], [
        ("flow target params", "[B 15 8 9]", "候选终端参数集合"),
        ("flow target weights", "[B 15 8]", "每个 teacher target 的采样概率"),
        ("flow target valid mask", "[B 15 8]", "屏蔽填充或无效 target"),
        ("flow primitive valid", "[B 15]", "指出哪些 primitive 至少有一个有效 target"),
    ], widths=[1.65, 1.3, 3.2])

    add_heading(doc, "第四层 模型加载与参数边界", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "318 to 389", "数据 模型 objective optimizer 和 generator 初始化")
    add_heading(doc, "加载顺序", 2)
    for number, text in enumerate((
        "`load_aero_checkpoint` 根据 baseline checkpoint 的权重形状重建 `YopoNetworkMoEV2`，加载 image backbone、state backbone、fusion MoE 和原始 YOPO head。Flow 与 CandidateCostHead 此时只是随机初始化。",
        "`load_phase8_best` 验证 Phase 8 summary、训练配置、update 15000、冻结审计与 SHA256，然后把正式 Flow 状态装入 `model.flow_head`。",
        "`load_cost_source` 接受 Phase 9 或 Phase 11 checkpoint，并核对它训练时依赖的 Flow SHA 是否等于刚加载的 Phase 8 Flow，随后装入 CandidateCostHead。",
        "`freeze_aero_train_flow_cost` 先冻结整个模型，再只打开 `flow_head` 与 `candidate_cost_head` 的 `requires_grad`。",
    ), 1):
        add_number(doc, text, number)

    add_heading(doc, "模型内部结构", 2)
    add_source_ref(doc, "policy/yopo_network_moe.py", "97 to 195", "AERO condition Flow 和 CostHead 的组合模型")
    add_code(doc, "YopoNetworkMoEV2\n"
                  "  image_backbone        frozen\n"
                  "  state_backbone        frozen\n"
                  "  fusion_moe            frozen\n"
                  "  yopo_head             frozen baseline reference\n"
                  "  flow_head             trainable\n"
                  "  candidate_cost_head    trainable\n"
                  "  state_transform        deterministic geometry")
    add_body(doc, "`extract_condition` 接受物理状态 `[B,9]`。它先做状态归一化与 primitive frame 展开，再与深度特征融合，最终输出 `[B,73,3,5]`。3 乘 5 网格与 15 个 lattice primitive 一一对应。后续两个 head 都复用同一份语义条件，但在各自更新中重新计算。")

    add_heading(doc, "参数统计", 2)
    add_table(doc, ["范围", "参数量", "训练状态"], [
        ("完整模型", "12665320", "包含 AERO Flow CostHead"),
        ("Flow 加 CostHead", "278349", "本阶段可训练"),
        ("AERO 表征与 YOPO head", "12386971", "冻结"),
    ], widths=[2.1, 1.4, 2.8])
    add_body(doc, "`model.eval()` 冻结 AERO 中 BatchNorm 等运行状态；随后单独调用 `flow_head.train()` 和 `candidate_cost_head.train()`。因此冻结不仅意味着无梯度，也意味着 AERO 的训练期 buffer 不会漂移。")

    add_heading(doc, "第五层 Flow 更新路径", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "160 to 196", "Flow 单独更新")
    add_body(doc, "Flow 更新的目标是保留 V2 teacher 的多模态分布，同时加入很弱的真实规划代价偏置。CostHead 完全不在这张计算图中。")

    add_heading(doc, "步骤一 提取冻结条件", 2)
    add_code(doc, "with torch.no_grad():\n    condition = model.extract_condition(batch['depth'], batch['state'])")
    add_body(doc, "AERO 前向存在，但 autograd 不记录它。Flow 可以把 `condition` 当作常量条件使用，却不能更新 image backbone、state backbone 或 fusion MoE。")

    add_heading(doc, "步骤二 从 teacher 分布抽取 x1", 2)
    add_source_ref(doc, "policy/flow_trainer.py", "17 to 55", "加权 target 抽样和 Flow Matching")
    add_body(doc, "每个有效 primitive 有最多 8 个 V2 target。`torch.multinomial` 按 `flow_target_weights` 抽一个，得到 `x1`，形状为 `[B,15,1,9]`。无效位置保持零，但最终 loss 只在 `flow_primitive_valid` 为真的 primitive 上求均值。")

    add_heading(doc, "步骤三 构造直线路径", 2)
    add_equation(doc, "xₜ = (1 - t)x₀ + tx₁")
    add_equation(doc, "v target = x₁ - x₀")
    add_equation(doc, "L FM = mean ||vθ(xₜ t condition) - (x₁ - x₀)||²")
    add_body(doc, "`x0` 来自标准高斯，`t` 来自 0 到 1 的均匀分布。Flow Head 学的是这条插值路径上的速度场，不是直接回归一个确定终点。teacher 的多模态性通过对 `x1` 的加权随机抽样进入训练。")

    add_heading(doc, "步骤四 可微采样规划候选", 2)
    add_source_ref(doc, "policy/flow_planning.py", "8 to 27", "保留计算图的四步显式 Euler 积分")
    add_equation(doc, "x step plus 1 = x step + vθ(x step t condition) divided by 4")
    add_body(doc, "从 `[B,15,4,9]` 高斯噪声开始，连续调用 Flow Head 四次。`sample_flow_candidates_differentiable` 没有 `no_grad`，所以真实规划代价可以沿四步积分回传到 Flow 参数。这里正是用户担心多步积分梯度的地方，因此程序只给这条路径很小的 `lambda_plan=0.01`。")

    add_heading(doc, "步骤五 组合 Flow loss", 2)
    add_equation(doc, "L FLOW = L FM + 0.01 L plan")
    add_body(doc, "默认 `tau_plan=0.2`。程序检查 loss 有限，执行 `backward()`，检查 Flow 梯度范数是否有限，然后只调用 `flow_optimizer.step()`。所谓 gradient clipping 使用上限为正无穷，实际没有裁剪数值，只承担非有限梯度检测。")

    add_heading(doc, "Flow Head 内部结构", 2)
    add_source_ref(doc, "policy/models/flow_head.py", "24 to 89", "primitive 条件向量场与采样器")
    add_table(doc, ["输入部分", "维度", "说明"], [
        ("当前状态 x t", "9", "终端位置 速度 加速度的归一化参数"),
        ("condition token", "73", "对应 primitive 的 AERO 融合特征"),
        ("time embedding", "64", "正弦时间编码再经两层 MLP"),
        ("primitive embedding", "32", "由 yaw pitch 的 sin cos 几何生成"),
        ("拼接输入", "178", "送入 hidden 256 的向量场 MLP"),
        ("向量场输出", "9", "当前位置的速度方向"),
    ], widths=[1.6, 0.85, 3.85])
    add_body(doc, "同一个 MLP 服务所有 15 个 primitive，但每个 primitive 有不同的 condition token 与几何 embedding。因此它不是 15 个互相独立的 head，而是共享参数的 primitive conditioned generator。")

    add_heading(doc, "第六层 真实规划代价路径", 1)
    add_source_ref(doc, "policy/flow_planning.py", "39 to 100", "候选投影 坐标变换和 YOPOLoss")
    add_body(doc, "`canonical_true_planning_cost` 是 Flow 规划正则、CostHead 标签和固定诊断共用的代价真值入口。复用同一入口可以避免训练标签与验证指标使用不同定义。")

    add_heading(doc, "从归一化参数到物理终端状态", 2)
    for number, text in enumerate((
        "Flow 原始输出先在物理转换边界执行 `clamp(-1,1)`。raw candidate 仍保留在返回值中，用于审计 clamp 行为。",
        "`pred_to_endstate_flow` 把 K 合并进 batch，复用原始 `pred_to_endstate`，将 9 维参数解释为终端位置、速度和加速度。",
        "位置前三维不是简单线性缩放。前两维调整 lattice 的 yaw 和 pitch，第三维控制半径；速度和加速度分别按 primitive 上限缩放并旋转回 body frame。",
        "`state_body2world` 再使用 observation 的位置与旋转矩阵，将候选终端状态、初始状态和目标转换到 world frame。",
    ), 1):
        add_number(doc, text, number)

    add_heading(doc, "YOPOLoss 的三个真值分量", 2)
    add_source_ref(doc, "loss/loss_function.py", "14 to 116", "轨迹平滑 安全和目标代价")
    add_table(doc, ["分量", "代码字段", "含义"], [
        ("安全", "safe", "通过 ESDF 与多项式轨迹计算障碍代价"),
        ("平滑", "smooth", "以 jerk 平方积分为核心的轨迹平滑代价"),
        ("目标", "goal", "轨迹终端与目标方向的一致性代价"),
        ("总成本", "total", "safe 加 smooth 加 goal 已包含各自权重"),
    ], widths=[1.0, 1.1, 4.2])
    add_body(doc, "函数将 `[B,15,K,9]` 展平为 `B*K*15` 条轨迹送入 `YOPOLoss`，再恢复为 `[B,15,K]`。map id 按 observation 和 candidate 复制，但每 15 条 primitive 仍保持连续，从而符合 `SafetyLoss` 的地图查询分组约定。")

    add_heading(doc, "Detached SoftMin 的真实含义", 2)
    add_source_ref(doc, "policy/flow_planning.py", "103 to 132", "每个 primitive 的低成本候选加权")
    add_equation(doc, "w k = softmax(-J k divided by tau plan)")
    add_equation(doc, "L plan = mean sum k w k J k")
    add_body(doc, "代码对 `w` 执行 detach，但不 detach `J`。因此 SoftMin 权重只负责在当前四个候选中强调低成本候选，反向传播时不会再计算权重随 cost 变化的二阶式耦合；梯度仍会从加权后的真实 cost 经过轨迹代价和 Euler 积分回到 Flow。")

    add_heading(doc, "第七层 CostHead 更新路径", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "199 to 240", "当前 Flow 候选上的安全感知 CostHead 更新")
    add_body(doc, "CostHead 更新紧接在 Flow update 之后。因此同一个 batch 上，CostHead 看到的是已经执行一次 `flow_optimizer.step()` 的最新 Flow，而不是 batch 开始时的 Flow。这个先后关系让 evaluator 追随 generator 的分布变化。")

    add_heading(doc, "候选与标签全部断开计算图", 2)
    add_code(doc, "with torch.no_grad():\n"
                  "    condition = model.extract_condition(...)\n"
                  "    noise = torch.randn([B, 15, 4, 9], generator=candidate_generator)\n"
                  "    raw = model.flow_head.sample(condition, 4, 4, noise=noise)\n"
                  "    labels = canonical_true_planning_cost(...)\n"
                  "    supervision = {condition_tokens.detach(), candidates.detach(), costs.detach()}")
    add_body(doc, "这一段是隔离设计的关键。虽然 Flow 也处于 train mode，但候选生成被完整放入 `torch.no_grad()`；监督字典又显式 detach。随后 CostHead loss 不可能穿过候选、真实代价、StateTransform 或四步 Flow 积分。")

    add_heading(doc, "Candidate CostHead 预测什么", 2)
    add_source_ref(doc, "policy/models/candidate_cost_head.py", "10 to 45", "候选条件代价模型")
    add_body(doc, "对每个 `[observation, primitive, candidate]`，CostHead 拼接 73 维条件 token、9 维候选参数和 4 维 primitive 几何，共 86 维。两层 hidden 256 MLP 输出四个标量。前三个经过 Softplus，确保预测的 safe、smooth、goal 分量非负；第四个作为 feasible logit。")
    add_equation(doc, "J predicted = safe predicted + smooth predicted + goal predicted + 10(1 - sigmoid(feasible logit))")
    add_body(doc, "部署选择使用 `total_pred_cost`。feasible logit 不是单独的二分类器，它通过最多 10 的 unsafe penalty 直接进入总排序分数。")

    add_heading(doc, "安全感知 CostHead loss", 2)
    add_source_ref(doc, "policy/candidate_cost_training.py", "167 to 229", "Phase 11 安全感知目标")
    add_equation(doc, "L COST = L total regression + 0.1 L total rank + 0.5 L components + 0.2 L safety rank")
    add_table(doc, ["项", "实现", "监督目标"], [
        ("L total regression", "SmoothL1", "总预测代价接近真实总成本"),
        ("L total rank", "listwise cross entropy", "120 个候选中的全局总代价排序"),
        ("L components", "SmoothL1", "safe smooth goal 三个分量分别准确"),
        ("L safety rank", "listwise cross entropy", "安全相关分数按真实 safe cost 排序"),
    ], widths=[1.45, 1.65, 3.35], font_size=8.9)
    add_body(doc, "listwise ranking 会把一个 observation 的 `[15,K]` 展平成 `15*K`。K train 为 4 时，每个 observation 最多同时比较 60 条候选，而不是只在各 primitive 内部排序。真实分布和预测分布都用负 cost 除以 temperature 形成 logits；真实概率被 detach。")

    add_heading(doc, "为什么没有总联合 loss", 2)
    add_body(doc, "代码不存在 `L_FLOW + alpha * L_COST` 这种跨模块总目标。Flow update 与 Cost update 各自清空自己的 optimizer、构造自己的图、执行自己的 backward 和 step。两条 loss 的量纲和数值范围无需直接比较，CostHead 的排序误差也不会被四步 Euler 链放大后污染 Flow。")
    add_table(doc, ["反向路径", "可收到梯度", "明确不会收到梯度"], [
        ("Flow backward", "flow head", "AERO YOPO head CostHead Target V2"),
        ("Cost backward", "candidate cost head", "AERO Flow StateTransform YOPOLoss Target V2"),
    ], widths=[1.35, 2.0, 3.1])

    add_heading(doc, "第八层 主训练循环与时序", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "451 to 509", "epoch 与 batch 循环")
    add_code(doc, "for epoch:\n"
                  "    for batch:\n"
                  "        batch = batch_to_device(batch, cuda)\n"
                  "        flow_details = flow_update(...)\n"
                  "        cost_details = cost_update(...)\n"
                  "        update += 1\n"
                  "        maybe diagnose\n"
                  "        maybe save periodic checkpoint\n"
                  "        maybe write JSON logs")
    add_body(doc, "一个 `update` 代表一对 optimizer step：一次 Flow step 加一次 CostHead step。正式运行的 16875 updates 实际包含 16875 次 Flow 参数更新和 16875 次 CostHead 参数更新。`samples_consumed` 每个 batch 只增加 64，因为两次更新共享同一批 observation。")

    add_heading(doc, "数据排列与精确恢复", 2)
    add_body(doc, "`epoch_loader` 使用 `seed + epoch` 生成固定 permutation。checkpoint 保存 `next_epoch` 和 `next_sample_offset`；恢复时根据 offset 截取同一 permutation。只要 identity、configuration、optimizer state 和三个 generator state 都一致，后续数据顺序与随机噪声可以继续。")

    add_heading(doc, "记录频率", 2)
    add_table(doc, ["事件", "默认间隔", "输出"], [
        ("训练记录", "每个 update", "内存中的 training records"),
        ("JSON 落盘", "500 updates", "training log json"),
        ("固定诊断", "2500 updates", "train val 全量诊断结构"),
        ("周期 checkpoint", "5000 updates", "joint 005000 等"),
        ("最终保存", "预算结束", "joint final 和 run summary"),
    ], widths=[1.35, 1.25, 3.85])

    add_heading(doc, "第九层 固定诊断与最佳 checkpoint", 1)
    add_source_ref(doc, "train_joint_flow_cost.py", "334 to 449", "固定 observation 固定噪声和 diagnose 闭包")
    add_body(doc, "诊断 observation 来自 Phase 7.10B 的 manifest，噪声来自同阶段保存的固定张量。每次诊断都会调用 `refresh_fixed_diagnostics()`，用当前 Flow 和同一份噪声重新生成候选，再用当前 CostHead 排序。这样候选变化来自 Flow 参数，而不是随机噪声变化。")

    add_heading(doc, "验证集指标", 2)
    add_table(doc, ["指标", "含义", "越小或越大"], [
        ("mean regret", "CostHead 选中轨迹真实成本减 oracle 最低真实成本", "越小"),
        ("p90 regret", "regret 的 90 分位", "越小"),
        ("mean safety gap", "选中轨迹 safe cost 减安全 oracle", "越小"),
        ("pure safety regret", "仅按安全维度评估部署选择", "越小"),
        ("better than AERO", "选中轨迹真实成本优于 deterministic AERO 的比例", "越大"),
    ], widths=[1.55, 3.9, 1.05], font_size=8.8)

    add_heading(doc, "checkpoint 选择键", 2)
    add_code(doc, "(regret gate violated,\n"
                  " regret violation amount,\n"
                  " mean safety gap,\n"
                  " mean regret,\n"
                  " p90 safety gap,\n"
                  " p90 regret,\n"
                  " negative better-than-AERO ratio)")
    add_body(doc, "默认 `max_total_regret_increase=0`，所以候选 checkpoint 的 mean regret 不能高于 update 0 基线。先满足这条硬门，再最小化 safety gap。比较采用约 1e-6 容差的字典序。正式训练中所有后续诊断都未超过 update 0，因此 `joint_best.pt` 保留初始 Phase 8 Flow 加 Phase 11 CostHead 的组合。")

    add_heading(doc, "一个容易忽略的实现细节", 2)
    add_body(doc, "`k_eval` 被参数检查锁定为 8 并写入 configuration，但诊断候选数实际上由 Phase 7.10B 保存的 `fixed_noise.shape[2]` 决定。当前 artifact 正好是 8，所以结果一致。若以后替换诊断噪声，仅修改 `k_eval` 不会改变真实诊断 K。")

    add_heading(doc, "第十层 恢复训练与完整性审计", 1)
    add_heading(doc, "checkpoint 保存内容", 2)
    add_source_ref(doc, "train_joint_flow_cost.py", "92 to 127", "保存与恢复联合状态")
    add_table(doc, ["字段", "为什么必须保存"], [
        ("flow head", "恢复 generator 参数"),
        ("candidate cost head", "恢复 evaluator 参数"),
        ("两个 optimizer", "恢复 Adam 动量和步数"),
        ("identity", "绑定 AERO Target V2 Flow 来源 Cost 来源和诊断来源"),
        ("configuration", "阻止用不同超参数继续同一 run"),
        ("progress", "恢复 epoch update sample offset"),
        ("三个 generator state", "恢复 FM 规划和 Cost 候选随机序列"),
    ], widths=[2.0, 4.5])
    add_body(doc, "恢复时要求 checkpoint 的 `phase`、`identity` 和 `configuration` 完全相等。加载 optimizer 后，`optimizer_to` 将 Adam state tensor 移到目标 GPU。")

    add_heading(doc, "最终审计", 2)
    add_source_ref(doc, "train_joint_flow_cost.py", "511 to 550", "状态哈希 预算检查和最终摘要")
    add_table(doc, ["审计项", "正式结果", "解释"], [
        ("actual updates", "16875", "完整预算"),
        ("samples consumed", "1080000", "360000 乘 3"),
        ("Flow state changed", "true", "Flow 确实更新"),
        ("Cost state changed", "true", "CostHead 确实更新"),
        ("AERO immutable state", "unchanged", "两个 trainable head 之外状态哈希一致"),
        ("Target V2 read only", "true", "训练前后 cache inventory 一致"),
        ("NaN Inf updates", "0", "所有训练记录有限"),
    ], widths=[2.05, 1.35, 3.1], font_size=8.9)
    add_body(doc, "源码中的审计字段名 `aero_flow_frozen_state_unchanged` 容易误读。实际哈希函数 `immutable_aero_state` 排除了 Flow 和 CostHead，因此它证明的是 AERO 与原始 YOPO 模块未变化，并不是证明 Flow 冻结。Flow 是否变化由单独的 `flow_state_changed` 证明。")

    add_heading(doc, "恢复逻辑的阅读提醒", 2)
    add_body(doc, "当前恢复路径会读取旧的 training 和 diagnostic records，但随后以恢复点模型重新计算 `baseline_metrics`，同时把 `best_key` 初始化为 `None`。如果恢复后再次触发诊断，第一次新诊断会自动成为新的 best，并可能覆盖原 `joint_best.pt`。这不影响本次从头完成的正式训练，但如果未来依赖中断恢复，应先修正为从历史 diagnostics 恢复原始 baseline、best key 与 best update。")

    add_heading(doc, "第十一层 正式训练结果解释", 1)
    add_source_ref(doc, "outputs/flow_phase12_joint/run_summary.json", "complete file", "本次正式训练摘要")
    add_table(doc, ["指标", "update 0", "update 16875", "变化"], [
        ("mean regret", "0.191955", "0.210052", "+0.018097"),
        ("mean safety gap", "0.153451", "0.155548", "+0.002097"),
        ("pure safety regret", "0.279336", "0.281283", "+0.001947"),
        ("better than AERO", "69.0 percent", "65.0 percent", "-4.0 points"),
    ], widths=[1.75, 1.35, 1.45, 1.55])
    add_body(doc, "训练过程稳定且两组参数都更新，但最终模型没有优于初始组合。由于 regret gate 不允许任何均值退化，`best_update=0`。所以两个最终文件的语义不同：")
    add_bullet(doc, "`joint_best.pt` 是本实验选择规则下的最佳模型，实际等价于训练开始时加载的 Phase 8 Flow 加 Phase 11 CostHead 组合，并包含联合格式的 optimizer 和 identity。")
    add_bullet(doc, "`joint_final.pt` 是完成 16875 次交替更新后的模型，用于研究训练动态或后续对比，不应被当作已证明更优的部署模型。")
    add_body(doc, "这次结果说明隔离式联合训练在工程上可行，但当前目标权重、学习率和同 batch 顺序并未改善固定离线选择指标。它不能推出联合训练思想无效，也不能证明增加训练轮数会自然变好；现有曲线已经显示中间点普遍高于基线。")

    add_heading(doc, "训练过程中各诊断点", 2)
    add_table(doc, ["update", "mean regret", "safety regret", "better than AERO"], [
        ("0", "0.191955", "0.279336", "0.690"),
        ("2500", "0.219300", "0.291815", "0.640"),
        ("5000", "0.252147", "0.337876", "0.615"),
        ("7500", "0.235662", "0.316148", "0.640"),
        ("10000", "0.223983", "0.306080", "0.635"),
        ("12500", "0.218413", "0.289460", "0.625"),
        ("15000", "0.273646", "0.354528", "0.635"),
        ("16875", "0.210052", "0.281283", "0.650"),
    ], widths=[1.25, 1.6, 1.65, 2.0])

    add_heading(doc, "本程序没有做什么", 2)
    for text in (
        "没有解冻或联合更新 AERO encoder 与 fusion MoE。",
        "没有修改 Target V2 teacher、target weights、YOPOLoss 或 SafetyLoss。",
        "没有让 CostHead loss 反向传播到 Flow。",
        "没有 AMP、学习率 scheduler、EMA 或梯度累积。",
        "没有在本次训练后自动执行 ROS 闭环验证。",
    ):
        add_bullet(doc, text)

    add_heading(doc, "第十二层 建议的源码阅读顺序", 1)
    add_body(doc, "如果准备亲自从头读代码，按下面顺序能减少来回跳转。先理解数据和形状，再理解数学目标，最后看诊断与工程保护。")
    add_table(doc, ["顺序", "文件和范围", "阅读目标"], [
        ("1", "train_joint_flow_cost.py 553 to 597", "先看 CLI 和默认实验配置"),
        ("2", "train_joint_flow_cost.py 294 to 389", "理解初始化 数据 模型 optimizer"),
        ("3", "policy/flow_v2_dataset.py 40 to 114", "理解一个 batch 的来源和 teacher 字段"),
        ("4", "policy/yopo_network_moe.py 97 to 195", "理解 condition Flow CostHead 的连接"),
        ("5", "train_joint_flow_cost.py 160 to 240", "理解两次独立更新"),
        ("6", "policy/flow_trainer.py 17 to 55", "理解 weighted Flow Matching"),
        ("7", "policy/models/flow_head.py 24 to 89", "理解向量场和 Euler sampling"),
        ("8", "policy/flow_planning.py 39 to 132", "理解真实 cost 与 SoftMin"),
        ("9", "policy/state_transform.py 12 to 70", "理解 9 维参数到物理终端状态"),
        ("10", "loss/loss_function.py 14 to 116", "理解三个真实代价分量"),
        ("11", "policy/models/candidate_cost_head.py 10 to 45", "理解预测 score 的构成"),
        ("12", "policy/candidate_cost_training.py 72 to 229", "理解总排序和安全排序"),
        ("13", "train_joint_flow_cost.py 408 to 550", "理解诊断 checkpoint 和审计"),
    ], widths=[0.65, 3.0, 2.65], font_size=8.6)

    add_heading(doc, "逐行调试建议", 2)
    add_body(doc, "第一次调试时，可在下列五个边界打断点。每到一个边界先核对 shape、`requires_grad` 和数值范围，再向下走。")
    for number, text in enumerate((
        "`flow_update` 第 165 行之后：condition 应为 `[B,73,3,5]` 且 `requires_grad=False`。",
        "`flow_matching_loss` 第 49 行之后：prediction、x0、x1 均为 `[B,15,1,9]`。",
        "`canonical_true_planning_cost` 第 84 行之后：三个 components 与 total 均为 `[B,15,K]`。",
        "`cost_update` 第 220 行之后：supervision 中的 condition、candidate 和 costs 都不应保留计算图。",
        "主循环两个 backward 之后：Flow update 期间 CostHead grad 应为空，Cost update 期间 Flow 不应产生新 grad。",
    ), 1):
        add_number(doc, text, number)

    add_heading(doc, "常用命令", 2)
    add_code(doc, "# 语法检查\n"
                  "python -m py_compile train_joint_flow_cost.py\n\n"
                  "# 单次 smoke test 需要新的输出目录\n"
                  "python train_joint_flow_cost.py --fresh --max-updates 1 \\\n"
                  "    --output-dir outputs/flow_phase12_smoke_new\n\n"
                  "# 正式训练\n"
                  "python train_joint_flow_cost.py --fresh \\\n"
                  "    --output-dir outputs/flow_phase12_joint\n\n"
                  "# 从周期 checkpoint 恢复时输出目录必须是原目录\n"
                  "python train_joint_flow_cost.py \\\n"
                  "    --resume outputs/flow_phase12_joint/joint_010000.pt \\\n"
                  "    --output-dir outputs/flow_phase12_joint")
    add_body(doc, "注意：正式输出目录已经存在，再次执行 `--fresh` 会主动报错。不要通过删除正式结果来绕过这项保护。需要新实验时使用新的 output directory，并在目录名中记录改变的超参数或实验目的。")

    add_heading(doc, "最后的心智检查", 1)
    add_body(doc, "读完代码后，应能用一句话复述本阶段：AERO 为每个 primitive 提供冻结条件特征；Flow 继续拟合 Target V2 多模态终端分布，并接受弱真实规划代价约束；CostHead 在当前 Flow 候选上学习真实总代价和安全排序；两者按顺序更新，但计算图严格隔离；固定噪声诊断用 regret gate 决定是否替换最佳 checkpoint。")

    doc.core_properties.title = "train joint flow cost 代码详解与训练阅读手册"
    doc.core_properties.subject = "AERO Flow Phase 12 alternating training code guide"
    doc.core_properties.author = "AERO Project"
    doc.core_properties.keywords = "AERO Flow Matching CandidateCostHead training"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
