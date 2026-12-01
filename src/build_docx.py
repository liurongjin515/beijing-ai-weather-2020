"""把 paper.md 编译成排版好的 Word 文档，插入图表。"""
import os, re
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")


def set_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_para(doc, text, size=12, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             space_after=6, line_spacing=1.5):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    if first_indent:
        pf.first_line_indent = Pt(size * 2)
    # 处理 **粗体**
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        r = p.add_run(seg)
        set_font(r, "宋体", size, bold=(i % 2 == 1))
    return p


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(12 if level == 1 else 8)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    r = p.add_run(text)
    set_font(r, "黑体", 14 if level == 1 else 12, bold=True)
    return p


def add_figure(doc, path, caption, width_cm=14.5):
    if not os.path.exists(path):
        print("缺图:", path)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(path, width=Cm(width_cm))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(10)
    r = c.add_run(caption)
    set_font(r, "宋体", 10.5)


def add_table1(doc):
    c = pd.read_csv(os.path.join(RES, "correction.csv"))
    t = c[c["method"] != "raw"].groupby(["var", "model", "method"])["improve_pct"].mean().unstack()
    order = {"graphcast": "GraphCast", "pangu": "Pangu-Weather", "hres": "IFS HRES"}
    rows = []
    for var, vname in [("t2m", "2 米气温"), ("ws10", "10 米风速")]:
        for m, mname in order.items():
            rows.append([vname, mname,
                         f"{t.loc[(var, m), 'linear']:+.1f}",
                         f"{t.loc[(var, m), 'qmap']:+.1f}",
                         f"{t.loc[(var, m), 'gbm']:+.1f}"])

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run("表 1  三种订正方法在测试集上的平均 RMSE 改善率（%，正值为改善）")
    set_font(r, "宋体", 10.5)

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = ["变量", "模型", "线性回归", "分位数映射", "梯度提升树"]
    for i, h in enumerate(hdr):
        cell = table.rows[0].cells[i]
        cell.text = ""
        rr = cell.paragraphs[0].add_run(h)
        set_font(rr, "宋体", 10.5, bold=True)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            rr = cells[i].paragraphs[0].add_run(v)
            set_font(rr, "宋体", 10.5)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def main():
    md = open(os.path.join(ROOT, "paper.md"), encoding="utf-8").read()
    lines = [l.rstrip() for l in md.split("\n")]

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.8)
    sec.top_margin = sec.bottom_margin = Cm(2.5)

    insert_after = {
        "### 3.1 研究区域与评估对象": [(os.path.join(FIG, "fig1_framework.png"),
                                     "图 1  研究技术路线", 15.0)],
        "### 4.1 整体精度随时效的变化": [(os.path.join(FIG, "fig2_case.png"),
                                          "图 2  2020 年 12 月典型时段内 24 小时预报与真值对比", 15.0),
                                         (os.path.join(FIG, "fig3_rmse_lead.png"),
                                          "图 3  2 米气温 RMSE 随预报时效的变化", 12.0)],
        "### 4.3 空间结构与系统性偏差": [(os.path.join(FIG, "fig4_bias_map.png"),
                                          "图 4  京津冀区域 48 小时预报的 2 米气温平均偏差", 14.0),
                                         (os.path.join(FIG, "fig5_structure.png"),
                                          "图 5  GraphCast 48 小时预报误差的结构特征", 15.0)],
    }

    i = 0
    current = None  # 当前所在章节标题

    def flush(section):
        """在章节结束处插入该章节的图表。"""
        if not section:
            return
        for key, items in insert_after.items():
            if key == section:
                for path, cap, w in items:
                    add_figure(doc, path, cap, w)
        if section.startswith("### 4.4"):
            add_table1(doc)
            add_figure(doc, os.path.join(FIG, "fig6_correction.png"),
                       "图 6  三种订正方法的平均改善率对比（2 米气温）", 14.0)

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(16)
            r = p.add_run(line[2:].strip())
            set_font(r, "黑体", 16, bold=True)
        elif line.startswith("## "):
            flush(current); current = line.strip()
            add_heading(doc, line[3:].strip(), 1)
        elif line.startswith("### "):
            flush(current); current = line.strip()
            add_heading(doc, line[4:].strip(), 2)
        elif line.startswith("$$") or (line.startswith("\\[") and line.endswith("\\]")):
            f = line.replace("$$", "").replace("\\[", "").replace("\\]", "").strip()
            if f:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(f)
                set_font(r, "Cambria Math", 11)
        else:
            add_para(doc, line)
        i += 1

    flush(current)

    out = os.path.join(ROOT, "AI气象大模型在北京城市尺度的误差诊断与偏差订正.docx")
    doc.save(out)

    # 字数统计
    body = re.sub(r"[#*`\[\]\(\)]", "", md)
    cn = len(re.findall(r"[\u4e00-\u9fff]", body))
    print(f"已生成: {out}")
    print(f"中文字符数: {cn}（要求 3000 以上）")


if __name__ == "__main__":
    main()
