"""43 把 THESIS_毕业设计论文.md 转成符合毕设格式要求的 Word（.docx）

环境里没有 python-docx（pip 源不可达），所以这里**直接生成 OOXML**：
一个 .docx 就是几个 XML 部件打成的 zip，完全可控、无外部依赖。

格式（按常见本科毕设规范）：
  · 页面 A4，上下 2.5 cm、左 3.0 cm、右 2.5 cm
  · 封面：题目 + 学生/学号/专业/学院/指导教师/日期（占位符，自行填写）
  · 章标题（第 X 章）：黑体 三号(16pt) 居中，段前段后 0.5 行，另起一页
  · 二级标题：黑体 四号(14pt) 左对齐；三级：黑体 小四(12pt)
  · 正文：宋体 / Times New Roman 小四(12pt)，行距 1.5 倍，首行缩进 2 字符
  · 表格：五号(10.5pt) 三线表，表头加粗居中
  · 公式：居中独立成段，公式编号右对齐
  · 页脚居中页码；目录为 Word 域（打开后 F9 或"更新域"即可生成）
  · 参考文献：五号，悬挂缩进

用法：
    python Anime_v3/scripts/43_thesis_to_docx.py
    （可选）--src/--dst 指定源 md 与输出 docx
"""
from __future__ import annotations

import argparse
import re
import zipfile
from datetime import date
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DEFAULT_SRC = DOCS / "THESIS_毕业设计论文.md"
DEFAULT_DST = DOCS / "THESIS_毕业设计论文.docx"

# ---------------------------------------------------------------- 单位换算
PT = 2            # 1pt = 2 half-points
CM = 567          # 1cm = 567 twips
SZ = {"小五": 9, "五号": 10.5, "小四": 12, "四号": 14, "小三": 15, "三号": 16, "小二": 18, "二号": 22}
SONG = "宋体"
HEI = "黑体"
KAI = "楷体"
ENG = "Times New Roman"
MONO = "Consolas"

TITLE = "基于生成对抗网络的动漫风格转换模型优化与系统实现"


# ---------------------------------------------------------------- 工具
def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(text: str, *, font=SONG, size=SZ["小四"], bold=False, italic=False, color=None) -> str:
    """一个 <w:r>。中文用东亚字体，西文用 Times New Roman。
    子元素顺序必须符合 OOXML schema：rFonts → b → bCs → i → color → sz → szCs。"""
    rpr = [f'<w:rFonts w:ascii="{ENG}" w:hAnsi="{ENG}" w:eastAsia="{font}" w:cs="{ENG}"/>']
    if bold:
        rpr += ["<w:b/>", "<w:bCs/>"]
    if italic:
        rpr.append("<w:i/>")
    if color:
        rpr.append(f'<w:color w:val="{color}"/>')
    rpr += [f'<w:sz w:val="{int(size * PT)}"/>', f'<w:szCs w:val="{int(size * PT)}"/>']
    return (f'<w:r><w:rPr>{"".join(rpr)}</w:rPr>'
            f'<w:t xml:space="preserve">{esc(text)}</w:t></w:r>')


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def runs(text: str, *, font=SONG, size=SZ["小四"], base_bold=False) -> str:
    """处理 **加粗** 与 `行内代码`。"""
    out = []
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(run(part[2:-2], font=font, size=size, bold=True))
        elif part.startswith("`") and part.endswith("`"):
            out.append(run(part[1:-1], font=MONO, size=size - 1))
        else:
            out.append(run(part, font=font, size=size, bold=base_bold))
    return "".join(out)


def para(xml_runs: str, *, align="both", indent_chars=0, before=0, after=0,
         line=360, keep=False, outline=None, page_break=False, right_tab=False) -> str:
    # 子元素顺序：keepNext → pageBreakBefore → tabs → spacing → ind → jc → outlineLvl
    ppr = []
    if keep:
        ppr.append("<w:keepNext/>")
    if page_break:
        ppr.append("<w:pageBreakBefore/>")
    if right_tab:
        ppr.append('<w:tabs><w:tab w:val="right" w:pos="8306"/></w:tabs>')
    ppr.append(f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>')
    if indent_chars:
        ppr.append(f'<w:ind w:firstLineChars="{indent_chars * 100}" '
                   f'w:firstLine="{int(indent_chars * SZ["小四"] * PT)}"/>')
    ppr.append(f'<w:jc w:val="{align}"/>')
    if outline is not None:
        ppr.append(f'<w:outlineLvl w:val="{outline}"/>')
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{xml_runs}</w:p>'


# ---------------------------------------------------------------- 公式
GREEK = {r"\gamma": "γ", r"\beta": "β", r"\mu": "μ", r"\sigma": "σ", r"\alpha": "α",
         r"\lambda": "λ", r"\cdot": "·", r"\times": "×", r"\sim": "~", r"\top": "ᵀ",
         r"\hat{y}": "ŷ", r"\mathbb{E}": "E", r"\lceil": "⌈", r"\rceil": "⌉",
         r"\log": "log", r"\exp": "exp", r"\;": " ", r"\, ": " ", r"\left": "", r"\right": "",
         r"\{": "{", r"\}": "}", r"\|": "‖", r"\nabla": "∇"}


def tex_to_text(tex: str) -> str:
    """把本文用到的少量 LaTeX 片段转成可读纯文本（Word 里不做公式对象）。"""
    s = " ".join(tex.split())
    # \frac{a}{b} / \underbrace{...}_{...} 等先做结构性替换
    s = re.sub(r"\\underbrace\{([^{}]*)\}_\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\begin{cases}", "").replace(r"\end{cases}", "")
    for k, v in GREEK.items():
        s = s.replace(k, v)
    s = re.sub(r"_\{?([A-Za-z0-9,]+)\}?", r"_\1", s)      # 下标去花括号
    s = re.sub(r"\^\{?([A-Za-z0-9,ᵀ]+)\}?", r"^\1", s)
    s = s.replace("\\", "").replace("  ", " ")
    return s.strip()


# ---------------------------------------------------------------- 表格
def table(rows: list[list[str]]) -> str:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    col_w = int(8306 / ncol)
    grid = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in range(ncol))
    border = (f'<w:tblBorders>'
              f'<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
              f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
              f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
              f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
              f'<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
              f'<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
              f'</w:tblBorders>')
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="8306" w:type="dxa"/><w:jc w:val="center"/>{border}'
           f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for i, r in enumerate(rows):
        trpr = "<w:trPr><w:tblHeader/></w:trPr>" if i == 0 else ""
        cells = []
        for c in r:
            cell_txt = re.sub(r"\*\*|`", "", c).strip()
            numeric = bool(re.match(r"^[−\-+]?[\d.,]+\s*[a-zA-Z%]*$", cell_txt))
            jc = "center" if i == 0 else ("right" if numeric else "left")
            bottom = ('<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                      '</w:tcBorders>') if i == 0 else ""
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>{bottom}'
                f'<w:vAlign w:val="center"/></w:tcPr>'
                + para(runs(c, size=SZ["五号"], base_bold=(i == 0)), align=jc, line=240,
                       before=30, after=30)
                + "</w:tc>")
        out.append(f'<w:tr>{trpr}{"".join(cells)}</w:tr>')
    out.append("</w:tbl>")
    # 表后留一点空隙
    out.append(para("", line=120, after=60))
    return "".join(out)


# ---------------------------------------------------------------- 文档骨架
def cover() -> str:
    p = [para(run("本科毕业设计（论文）", font=HEI, size=SZ["小二"]), align="center",
              before=1200, after=600, line=360)]
    p.append(para(run(TITLE, font=HEI, size=SZ["二号"], bold=True), align="center",
                  before=600, after=1200, line=480))
    info = [("学　　院", "____________________"), ("专　　业", "____________________"),
            ("班　　级", "____________________"), ("学　　号", "____________________"),
            ("姓　　名", "____________________"), ("指导教师", "____________________"),
            ("完成日期", f"{date.today().year} 年     月     日")]
    for k, v in info:
        p.append(para(run(f"{k}：", font=HEI, size=SZ["四号"]) + run(v, font=SONG, size=SZ["四号"]),
                      align="center", before=120, after=120, line=400))
    p.append(para("", line=240))
    p.append(para(run("（说明：本封面信息为占位符，请按学校模板填写）", font=KAI, size=SZ["小五"],
                      italic=True), align="center", before=240, after=0, line=240))
    return "".join(p)


def toc_field() -> str:
    fld = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
           '<w:r><w:instrText xml:space="preserve">TOC \\o "1-3" \\h \\z \\u</w:instrText></w:r>'
           '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
    hint = run("（在 Word 中右键“更新域”或按 F9 生成目录）", font=KAI, size=SZ["小四"])
    end = '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    return para(fld + hint + end, align="left", line=360)


def styles_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr>
<w:rFonts w:ascii="{ENG}" w:hAnsi="{ENG}" w:eastAsia="{SONG}" w:cs="{ENG}"/>
<w:sz w:val="{SZ['小四'] * PT}"/><w:szCs w:val="{SZ['小四'] * PT}"/>
</w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:line="360" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="table" w:styleId="TableNormal"><w:name w:val="Normal Table"/></w:style>
</w:styles>'''


def footer_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:p><w:pPr><w:jc w:val="center"/></w:pPr>
<w:r><w:rPr><w:rFonts w:ascii="{ENG}" w:eastAsia="{SONG}"/><w:sz w:val="{SZ['小五'] * PT}"/></w:rPr>
<w:fldChar w:fldCharType="begin"/></w:r>
<w:r><w:rPr><w:sz w:val="{SZ['小五'] * PT}"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
<w:r><w:rPr><w:sz w:val="{SZ['小五'] * PT}"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>
<w:r><w:rPr><w:sz w:val="{SZ['小五'] * PT}"/></w:rPr><w:t>1</w:t></w:r>
<w:r><w:rPr><w:sz w:val="{SZ['小五'] * PT}"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>
</w:p></w:ftr>'''


CONTENT_TYPES = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>'''

RELS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>'''

DOC_RELS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
</Relationships>'''


def core_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:title>{esc(TITLE)}</dc:title><dc:creator>毕业设计</dc:creator>
<cp:lastModifiedBy>毕业设计</cp:lastModifiedBy>
<dcterms:created xsi:type="dcterms:W3CDTF">{date.today()}T00:00:00Z</dcterms:created>
<dcterms:modified xsi:type="dcterms:W3CDTF">{date.today()}T00:00:00Z</dcterms:modified>
</cp:coreProperties>'''

APP_XML = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
<Application>thesis-to-docx</Application></Properties>'''


# ---------------------------------------------------------------- 主转换逻辑
CHAPTER = re.compile(r"^##\s+(第\s*\d+\s*章.*|摘要|Abstract|目录|参考文献|致谢|附录.*)$")
NUMHEAD = re.compile(r"^###\s+(\d+\.\d+.*)$")
SUBHEAD = re.compile(r"^#{3,4}\s+(.+)$")


def convert(md: str) -> tuple[str, int, int]:
    """返回 (body_xml, 段落数, 表格数)。"""
    lines = md.splitlines()
    body: list[str] = [cover(), para("", line=240, page_break=True)]
    np, nt = 0, 0
    i = 0
    in_code = False
    code_buf: list[str] = []
    in_math = False
    math_buf: list[str] = []
    in_refs = False

    def emit(x: str) -> None:
        nonlocal np
        body.append(x)
        np += 1

    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()

        # --- 代码块 ---
        if s.startswith("```"):
            if in_code:
                for cl in code_buf:
                    emit(para(run(cl if cl else " ", font=MONO, size=SZ["五号"]), align="left",
                              indent_chars=0, line=240))
                code_buf = []
                in_code = False
                emit(para("", line=120))
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(ln.rstrip())
            i += 1
            continue

        # --- 独立公式 ---
        if s == "$$":
            if in_math:
                txt = tex_to_text(" ".join(math_buf))
                emit(para(run(txt, font=SONG, size=SZ["小四"]), align="center",
                          before=120, after=120, line=360))
                math_buf = []
                in_math = False
            else:
                in_math = True
            i += 1
            continue
        if in_math:
            math_buf.append(s)
            i += 1
            continue

        if not s or set(s) <= {"-", "*", "_"} and len(s) >= 3:
            i += 1
            continue

        # --- 表格 ---
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                emit(table(rows))
                nt += 1
            continue

        # --- 一级标题（章）---
        m = CHAPTER.match(s)
        if m:
            t = m.group(1).strip()
            in_refs = t.startswith("参考文献")
            if t == "摘要":
                t = "摘　要"
            elif t == "目录":
                t = "目　录"
            emit(para(run(t, font=HEI, size=SZ["三号"], bold=True), align="center",
                      before=240, after=240, line=360, outline=0, page_break=True, keep=True))
            if t == "目　录":
                emit(toc_field())
            i += 1
            continue

        # --- 二级/三级标题 ---
        m = NUMHEAD.match(s)
        if m:
            emit(para(run(m.group(1).strip(), font=HEI, size=SZ["四号"], bold=True), align="left",
                      before=180, after=120, line=360, outline=1, keep=True))
            i += 1
            continue
        m = SUBHEAD.match(s)
        if m:
            emit(para(run(m.group(1).strip(), font=HEI, size=SZ["小四"], bold=True), align="left",
                      before=120, after=80, line=360, outline=2, keep=True))
            i += 1
            continue

        # --- 引用块 ---
        if s.startswith(">"):
            txt = s.lstrip("> ").strip()
            emit(para(runs(txt, size=SZ["五号"]), align="both", indent_chars=2, before=40, after=40))
            i += 1
            continue

        # --- 无序列表 / 有序列表 ---
        if re.match(r"^[-*]\s+", s):
            emit(para(run("• ", font=SONG) + runs(re.sub(r"^[-*]\s+", "", s)), align="both",
                      indent_chars=2, before=20, after=20))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", s):
            num = re.match(r"^(\d+)\.\s+", s).group(1)
            emit(para(run(f"({num}) ", font=SONG) + runs(re.sub(r"^\d+\.\s+", "", s)), align="both",
                      indent_chars=2, before=20, after=20))
            i += 1
            continue

        # --- 普通段落 ---
        if in_refs:
            emit(para(runs(s, size=SZ["五号"]), align="both", indent_chars=0, before=20, after=20))
        else:
            emit(para(runs(s), align="both", indent_chars=2, before=20, after=20))
        i += 1

    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1701" '
            'w:header="851" w:footer="992" w:gutter="0"/>'
            '<w:cols w:space="425"/><w:docGrid w:type="lines" w:linePitch="312"/></w:sectPr>')
    doc = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<w:body>{"".join(body)}{sect}</w:body></w:document>'''
    return doc, np, nt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)

    md = src.read_text(encoding="utf-8")
    doc, np, nt = convert(md)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", styles_xml())
        z.writestr("word/footer1.xml", footer_xml())
        z.writestr("word/_rels/document.xml.rels", DOC_RELS)
        z.writestr("docProps/core.xml", core_xml())
        z.writestr("docProps/app.xml", APP_XML)

    kb = dst.stat().st_size / 1024
    print(f"写出 {dst}")
    print(f"  段落 {np} 个、表格 {nt} 个、体积 {kb:.0f} KB")
    print("  校验：zip 完整性 + XML 可解析 …")
    from xml.etree import ElementTree as ET
    with zipfile.ZipFile(dst) as z:
        bad = z.testzip()
        for n in z.namelist():
            ET.fromstring(z.read(n))
    print(f"  {'OK' if bad is None else 'BAD: ' + str(bad)}")


if __name__ == "__main__":
    main()
