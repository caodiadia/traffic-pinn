#!/usr/bin/env python3
"""Export the advisor one-page Markdown into DOCX and PDF for sharing."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "论文" / "导出"
OUT_DESKTOP = Path.home() / "Desktop" / "导师汇报一页纸-v0.10.docx"
PDF_FONT_NAME = "ArialUnicode"
PDF_FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")

IMAGES = [
    ("E1 建模对照", ROOT / "outputs" / "advisor_report" / "fig_sequential_benchmark.png"),
    ("B1 精度与速度", ROOT / "outputs" / "advisor_report" / "fig_tv_surrogate.png"),
    ("敏感路段诊断", ROOT / "outputs" / "sensitive_links" / "sensitive_links.png"),
    ("守恒修正诊断", ROOT / "outputs" / "conservation_diagnostics" / "conservation_summary.png"),
]


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_doc_defaults(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)

    styles = doc.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "黑体"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_docx_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value


def add_scaled_picture(doc: Document, path: Path, max_width_in: float = 6.2) -> None:
    from PIL import Image as PILImage
    with PILImage.open(path) as img:
        width, height = img.size
    aspect = height / width
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(max_width_in), height=Inches(max_width_in * aspect))


def export_docx(path: Path) -> None:
    doc = Document()
    set_doc_defaults(doc)

    title = doc.add_heading("导师汇报一页纸（路线 B）", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("题目：").bold = True
    p.add_run("时变需求下基于序贯静态 UE 与 PINN 代理的快速交通分配\n")
    p.add_run("汇报人：（填写）    日期：2026-07-02（v0.10）")

    doc.add_heading("1. 做什么（30 秒）", level=2)
    doc.add_paragraph(
        "早高峰 OD 随时间变，反复跑 Frank–Wolfe 太慢。三件事："
        "序贯 UE + BPR 反馈建模；B1 毫秒级推断；PDI/LSI 解释反馈热点。"
    )

    doc.add_heading("2. 核心数字", level=2)
    add_docx_table(
        doc,
        ["实验", "结果"],
        [
            ["Sioux Falls B1（主模型）", "WMAPE 5.09%，加速 85.74×"],
            ["序贯 vs 独立 UE", "FlowDiff 38.47%"],
            ["Grid 8×8 时变 B1（第二轮，主文）", "WMAPE 22.98%，加速 145.9×，推断 0.24 ms"],
            ["Grid 10×10 时变 B1", "WMAPE 21.33%，加速 319.8×，推断 0.29 ms"],
            ["Grid 5×5 冒烟", "WMAPE 38.45%，加速 21.1×"],
            ["守恒 λ=0.01", "节点残差 161.5 veh（SF）"],
            ["敏感时段/走廊", "T4；15↔16"],
        ],
    )

    doc.add_paragraph("补充实验（不替代主结果）：")
    add_docx_table(
        doc,
        ["实验", "结果", "口径"],
        [
            ["Grid8 T5 加权增训", "T5 56.7%→53.5%，但整体 WMAPE 26.0% ↑", "局限/消融：尾段专项有代价"],
            ["HetGAT-lite 静态对照", "WMAPE 3.59%，残差 6444 veh", "非完整 HetGAT；无时变、守恒差"],
        ],
    )

    doc.add_heading("3. 附图（6 张）", level=2)
    for item in [
        "outputs/figures/fig_framework.png — 图1（含 MLP 逻辑）",
        "fig_sequential_benchmark.png — E1",
        "fig_tv_surrogate.png — SF B1",
        "conservation_summary.png — λ 消融",
        "sensitive_links.png — E4",
        "fig_grid_scalability.png — FW 规模",
    ]:
        doc.add_paragraph(item, style="List Number")
    doc.add_paragraph("完整稿：论文/论文初稿.md v0.10；Word：论文/导出/论文初稿-v0.10.docx")

    doc.add_heading("4. 导师四项反馈落实情况", level=2)
    add_docx_table(
        doc,
        ["项", "状态"],
        [
            ["图1 网络逻辑图", "✅"],
            ["§5 紧扣 §4", "✅ v0.6+"],
            ["Grid+时变", "✅ 表9 Grid8 22.98% + Grid10 21.33%"],
            ["规模+对照优先", "✅ Grid8/10 + T5 消融 + HetGAT-lite 对照"],
        ],
    )

    doc.add_heading("5. 下一步", level=2)
    doc.add_paragraph("英文 §3–6；发导师 v0.10；投稿前视情况补完整 HetGAT 复现。")

    doc.save(path)


def pdf_image(path: Path, max_width: float, max_height: float) -> Image:
    with PILImage.open(path) as img:
        width, height = img.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def export_pdf(path: Path) -> None:
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase.pdfmetrics import registerFont
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    registerFont(TTFont(PDF_FONT_NAME, str(PDF_FONT_PATH)))
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=1.15 * cm,
        leftMargin=1.15 * cm,
        topMargin=1.05 * cm,
        bottomMargin=1.05 * cm,
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle("cn", parent=styles["Normal"], fontName=PDF_FONT_NAME, fontSize=9.5, leading=13)
    title = ParagraphStyle("title", parent=normal, fontSize=17, leading=22, alignment=TA_CENTER, spaceAfter=5)
    h2 = ParagraphStyle("h2", parent=normal, fontSize=12.5, leading=16, textColor=colors.HexColor("#17365D"), spaceBefore=7, spaceAfter=4)
    small = ParagraphStyle("small", parent=normal, fontSize=8.5, leading=11)
    center = ParagraphStyle("center", parent=normal, alignment=TA_CENTER)

    story = [
        Paragraph("导师汇报一页纸（路线 B）", title),
        Paragraph("题目：时变需求下基于序贯静态 UE 与 PINN 代理的快速交通分配<br/>汇报人：（填写）　日期：2026年6月10日", center),
        Spacer(1, 0.15 * cm),
        Paragraph("1. 做什么（30 秒）", h2),
        Paragraph("早高峰 OD 随时间变，反复跑 Frank-Wolfe 太慢。我们做了三件事：", normal),
        Paragraph("1. 建模：序贯静态 UE + 上一时段流量经 BPR 反馈到本时段路阻（准动态，非完整 DUO）。<br/>2. 求解：用 PINN 一次推断多时段全网流量，毫秒级。<br/>3. 解释：对比「独立分时段 UE」与「序贯反馈 UE」，找敏感时段和瓶颈路段。", normal),
        Paragraph("2. 三条创新点", h2),
    ]

    def add_table(data, widths):
        table = Table(data, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), PDF_FONT_NAME),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)

    add_table(
        [["#", "层面", "一句话"], ["1", "建模", "序贯静态 UE + BPR 跨时段路阻反馈"], ["2", "求解", "时变 PINN 代理（FW 教师 + 守恒损失）"], ["3", "解释", "成对对照 + 敏感路段/时段诊断"]],
        [1.0 * cm, 2.0 * cm, 13.0 * cm],
    )
    story.append(Paragraph("3. 核心数字（请导师拍板的数据）", h2))
    add_table(
        [
            ["实验", "结果"],
            ["序贯 vs 独立（建模必要性）", "链路流量平均差 38.5%，VHT +1.6%"],
            ["时变 PINN B1（主模型）", "full-OD supply + λ=0.01 后 WMAPE 5.09%，加速 ~85.74x"],
            ["B2（OD+路阻，消融）", "WMAPE 8.88%，加速 ~38.9x（慢于 B1，作机制对照）"],
            ["敏感时段/走廊", "第 4 时段反馈最强；15-16、15-9 一带"],
            ["K=1 是否够用", "K=1/2/3 结果相同，K=1 即可"],
        ],
        [7.0 * cm, 9.0 * cm],
    )

    story.append(Paragraph("4. 图表证据", h2))
    for idx, (label, img) in enumerate(IMAGES):
        block = [
            Paragraph(f"{label}：{img.relative_to(ROOT)}", small),
            pdf_image(img, max_width=16.0 * cm, max_height=7.2 * cm),
            Spacer(1, 0.18 * cm),
        ]
        story.append(KeepTogether(block))
        if idx == 1:
            story.append(PageBreak())

    story.extend([
        Paragraph("5. 请导师确认（勾选）", h2),
        Paragraph("□ T=5 高峰比例是否定稿？　□ 主模型用 B1、B2 作机制对照是否同意？<br/>□ full-OD 守恒修正后的 B1 作为主结果是否同意？　□ 完整 DUO 只放未来工作是否同意？<br/>□ 投稿方向：TR-B/C/E 或 Transportation Letters，有无偏好？", normal),
        Paragraph("6. 下一步", h2),
        Paragraph("1. 按「论文/论文初稿.md」扩成英文稿。<br/>2. 整理 Related Work（NN 交通分配 + 准动态 TA）。<br/>3. 可选：Grid+时变、T 敏感性、feedback mode 消融。", normal),
        Paragraph("7. 文档与代码位置", h2),
        Paragraph("仓库：/Users/admin/Desktop/dynamic（GitHub: Caodiadia/traffic-pinn）<br/>实验复现：见 周报.md 第九节命令；创新点与图表对应：创新点-实验图表对应.md", normal),
    ])

    doc.build(story)


def export_compact_pdf(path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase.pdfmetrics import registerFont
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    registerFont(TTFont(PDF_FONT_NAME, str(PDF_FONT_PATH)))
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=1.1 * cm,
        leftMargin=1.1 * cm,
        topMargin=0.95 * cm,
        bottomMargin=0.95 * cm,
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle("cn_compact", parent=styles["Normal"], fontName=PDF_FONT_NAME, fontSize=9.2, leading=12.2)
    title = ParagraphStyle("title_compact", parent=normal, fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=5)
    h2 = ParagraphStyle("h2_compact", parent=normal, fontSize=12.2, leading=15, textColor=colors.HexColor("#17365D"), spaceBefore=6, spaceAfter=3)
    center = ParagraphStyle("center_compact", parent=normal, alignment=TA_CENTER)

    story = [
        Paragraph("导师汇报一页纸（路线 B）", title),
        Paragraph("题目：时变需求下基于序贯静态 UE 与 PINN 代理的快速交通分配", center),
        Paragraph("汇报人：（填写）　日期：2026年6月10日", center),
        Paragraph("1. 做什么", h2),
        Paragraph("早高峰 OD 随时间变，反复跑 Frank-Wolfe 太慢。本文围绕三件事展开：建模、求解、解释。", normal),
    ]

    def add_table(data, widths):
        table = Table(data, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), PDF_FONT_NAME),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(table)

    story.append(Paragraph("2. 三条创新点", h2))
    add_table(
        [["#", "层面", "一句话"], ["1", "建模", "序贯静态 UE + BPR 跨时段路阻反馈"], ["2", "求解", "时变 PINN 代理：FW 教师 + 多时段快速推断"], ["3", "解释", "独立 UE vs 反馈 UE 成对对照，识别敏感路段/时段"]],
        [1.0 * cm, 2.0 * cm, 13.0 * cm],
    )
    story.append(Paragraph("3. 核心数字", h2))
    add_table(
        [
            ["实验", "结果"],
            ["序贯 vs 独立", "链路流量平均差 38.5%，VHT +1.6%，说明跨时段反馈不可忽略"],
            ["时变 PINN B1", "full-OD supply + λ=0.01 后 WMAPE 5.09%，加速约 85.74×，作为主模型"],
            ["B2（OD+路阻）", "WMAPE 8.88%，自回归推断更慢，作为显式路阻输入机制对照"],
            ["敏感诊断", "第 4 时段反馈最强；15-16、15-9 一带最敏感"],
            ["K 设置", "K=1/2/3 结果相同，早高峰场景下 K=1 即可"],
        ],
        [5.3 * cm, 10.8 * cm],
    )
    story.append(Paragraph("4. 图表证据", h2))
    add_table(
        [
            ["图", "路径", "用途"],
            ["图 1", "outputs/advisor_report/fig_sequential_benchmark.png", "建模必要性"],
            ["图 2", "outputs/advisor_report/fig_tv_surrogate.png", "B1 精度与速度"],
            ["图 3", "outputs/sensitive_links/sensitive_links.png", "敏感路段诊断"],
            ["图 4", "outputs/conservation_diagnostics/conservation_summary.png", "守恒修正诊断"],
        ],
        [1.4 * cm, 9.0 * cm, 5.7 * cm],
    )
    story.append(Paragraph("5. 请导师确认", h2))
    story.append(Paragraph("□ T=5 高峰比例是否定稿？　□ 主模型用 B1、B2 作机制对照是否同意？<br/>□ full-OD 守恒修正后的 B1 作为主结果是否同意？　□ 完整 DUO 只放未来工作是否同意？<br/>□ 投稿方向：TR-B/C/E 或 Transportation Letters，有无偏好？", normal))
    story.append(Paragraph("6. 下一步", h2))
    story.append(Paragraph("1. 按论文初稿继续扩成英文稿。<br/>2. 整理 Related Work：NN 交通分配 + 准动态 TA。<br/>3. 可选补充：Grid+时变、T 敏感性、feedback mode 消融。", normal))
    story.append(Paragraph("7. 位置", h2))
    story.append(Paragraph("仓库：/Users/admin/Desktop/dynamic；创新点与图表对应：创新点-实验图表对应.md；复现命令：周报.md 第九节。", normal))
    doc.build(story)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docx_path = OUT_DIR / "导师汇报一页纸-路线B-v0.10.docx"
    export_docx(docx_path)
    export_docx(OUT_DESKTOP)
    print(docx_path)
    print(OUT_DESKTOP)
    try:
        pdf_path = OUT_DIR / "导师汇报一页纸-路线B.pdf"
        compact_pdf_path = OUT_DIR / "导师汇报一页纸-路线B-文字版.pdf"
        export_pdf(pdf_path)
        export_compact_pdf(compact_pdf_path)
        print(pdf_path)
        print(compact_pdf_path)
    except ModuleNotFoundError:
        print("(PDF skipped: reportlab not installed)")


if __name__ == "__main__":
    main()
