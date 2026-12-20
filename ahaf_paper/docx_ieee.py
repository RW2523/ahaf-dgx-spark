"""Small writer for an IEEE-style two-column Word file: headings, styled paragraphs, native equations and tables."""
import re
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
COL = 3.42          # column width, inches


# ------------------------------------------------------------------ equations (OMML)
def esc(t): return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def r(t, plain=False):
    return f'<m:r>{"<m:rPr><m:nor/></m:rPr>" if plain else ""}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{esc(t)}</m:t></m:r>'
def rr(x): return x if x.startswith("<m:") else r(x)
def sub(a, b): return f"<m:sSub><m:e>{rr(a)}</m:e><m:sub>{rr(b)}</m:sub></m:sSub>"
def sup(a, b): return f"<m:sSup><m:e>{rr(a)}</m:e><m:sup>{rr(b)}</m:sup></m:sSup>"
def frac(a, b): return f"<m:f><m:num>{rr(a)}</m:num><m:den>{rr(b)}</m:den></m:f>"
def sqrt(a): return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{rr(a)}</m:e></m:rad>'
def summ(lo, hi, e):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{"" if hi else "<m:supHide m:val=" + chr(34) + "1" + chr(34) + "/>"}</m:naryPr>'
            f"<m:sub>{rr(lo)}</m:sub><m:sup>{rr(hi) if hi else ''}</m:sup><m:e>{rr(e)}</m:e></m:nary>")
def par(a): return f"<m:d><m:e>{rr(a)}</m:e></m:d>"


def roman(n):
    out = ""
    for v, t in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v: out, n = out + t, n - v
    return out


class Paper:
    """Labels of tables and figures are placeholders. Build the paper twice: the first pass records the order in which
    they appear, the second (number=first.order) prints consecutive numbers and rewrites every reference."""
    def __init__(self, number=None):
        self.order = {"T": [], "F": []}; self.used = {"T": set(), "F": set()}
        self.tmap = {a: roman(i) for i, a in enumerate(number["T"], 1)} if number else None
        self.fmap = {a: str(i) for i, a in enumerate(number["F"], 1)} if number else None
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name, st.font.size = "Times New Roman", Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.space_after = st.paragraph_format.space_before = Pt(0)
        for k in (1, 2):
            h = self.d.styles[f"Heading {k}"]
            h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Times New Roman", Pt(10), False, RGBColor(0, 0, 0)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                h.element.rPr.rFonts.attrib.pop(qn(a), None)
            h.paragraph_format.keep_with_next = True
        self.d.styles["Heading 2"].font.italic = True
        self._page(self.d.sections[0], 1)

    def _page(self, s, cols):
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = Inches(0.7)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(0.9)
        c = s._sectPr.find(qn("w:cols"))
        if c is None:
            c = OxmlElement("w:cols"); s._sectPr.append(c)
        c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), "370")

    def columns(self, n):
        self._page(self.d.add_section(WD_SECTION.CONTINUOUS), n)

    # text -------------------------------------------------------------
    def renumber(self, text):
        def t(m): self.used["T"].update(re.findall(r"[IVXL]+", m[2])); return m[1] + re.sub(r"[IVXL]+", lambda k: self.tmap[k[0]] if self.tmap else k[0], m[2])
        def f(m): self.used["F"].update(re.findall(r"\d+", m[2])); return m[1] + re.sub(r"\d+", lambda k: self.fmap[k[0]] if self.fmap else k[0], m[2])
        text = re.sub(r"((?:Tables?|TABLE) )([IVXL]+(?:(?:, (?:and )?| and | to )[IVXL]+)*)\b", t, text)
        return re.sub(r"(Figs?\. )(\d+(?:(?:, (?:and )?| and | to )\d+)*)", f, text)

    def runs(self, p, text, size=None, bold=None, italic=None):
        text = self.renumber(text)
        text = re.sub("([𝒳𝒴])", r"<m>\1</m>", text)
        for part in re.split(r"(<m>.*?</m>|<[bi]>.*?</[bi]>|<sub>.*?</sub>|<sup>.*?</sup>)", text):
            if not part: continue
            m = re.match(r"<(b|i|sub|sup|m)>(.*)</\1>$", part, re.S)
            x = p.add_run(m[2] if m else part)
            if size: x.font.size = Pt(size)
            if bold: x.bold = True
            if italic: x.italic = True
            if m:
                if m[1] == "b": x.bold = True
                if m[1] == "m":
                    x.font.name = "Cambria Math"
                if m[1] == "i": x.italic = not italic
                if m[1] == "sub": x.font.subscript = True
                if m[1] == "sup": x.font.superscript = True
        return p

    def title(self, t):
        self.runs(self._p(AL.CENTER, after=8), t, 23)

    def _p(self, align=AL.JUSTIFY, before=0, after=0, indent=0, keep=False):
        p = self.d.add_paragraph(); f = p.paragraph_format
        p.alignment, f.space_before, f.space_after, f.first_line_indent, f.keep_with_next = align, Pt(before), Pt(after), Inches(indent), keep
        f.widow_control = True
        return p

    def center(self, t, size=10, after=0, italic=False): self.runs(self._p(AL.CENTER, after=after), t, size, italic=italic)
    def p(self, t, indent=0.14): self.runs(self._p(indent=indent), t)
    def small(self, t, size=9, bold=False, indent=0.14, after=0): self.runs(self._p(indent=indent, after=after), t, size, bold=bold)

    def h1(self, t):
        p = self.d.add_heading(level=1); p.alignment = AL.CENTER
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(10), Pt(4)
        num, rest = t.split(" ", 1) if re.match(r"^[IVX]+\. ", t) else ("", t)
        if num: p.add_run(num + " ")
        x = p.add_run(rest); x.font.small_caps = True

    def h2(self, t):
        p = self.d.add_heading(level=2); p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(7), Pt(2); p.add_run(t)

    def items(self, xs):
        for x in xs:
            p = self._p(); p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.28), Inches(-0.18)
            self.runs(p, x)

    def eq(self, omml, n=None):
        p = self._p(AL.LEFT, 4, 4)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(COL / 2), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(COL), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        p._p.append(parse_xml(f'<m:oMath xmlns:m="{M}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{omml}</m:oMath>'))
        if n: p.add_run(f"\t({n})")

    # floats (kept in line, in order) -----------------------------------
    def fig(self, path, caption, width=COL):
        self.order["F"].append(re.match(r"Fig\. (\d+)", caption)[1])
        p = self._p(AL.CENTER, 8, 2, keep=True); p.add_run().add_picture(str(path), width=Inches(width))
        pr = p._p.findall(".//" + qn("wp:docPr"))[0]; pr.set("descr", re.sub("<.*?>", "", caption))
        self.runs(self._p(after=8), caption, 8)

    def table(self, num, title, head, rows, note=None, widths=None, size=7.5, bold_rows=(), width=COL, align=None):
        self.order["T"].append(num)
        self.runs(self._p(AL.CENTER, 8, 0, keep=True), f"TABLE {num}", 8)
        p = self._p(AL.CENTER, 0, 3, keep=True); x = p.add_run(title); x.font.size, x.font.small_caps = Pt(8), True
        t = self.d.add_table(rows=1 + len(rows), cols=len(head)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        widths = widths or [1] * len(head); tot = sum(widths)
        pr = t._tbl.tblPr
        pr.append(parse_xml('<w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:top w:val="single" w:sz="8" w:color="000000"/><w:bottom w:val="single" w:sz="8" w:color="000000"/></w:tblBorders>'))
        pr.append(parse_xml('<w:tblCellMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'))
        for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths): g.set(qn("w:w"), str(int(1440 * width * w / tot)))
        for i, row in enumerate([head, *rows]):
            tr = t.rows[i]
            trp = tr._tr.get_or_add_trPr(); trp.append(OxmlElement("w:cantSplit"))
            if i == 0: trp.append(OxmlElement("w:tblHeader"))
            for j, v in enumerate(row):
                c = tr.cells[j]; c.width = Inches(width * widths[j] / tot)
                p = c.paragraphs[0]; p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                a = (align or ["l"] + ["c"] * (len(head) - 1))[j]
                p.alignment = AL.LEFT if a == "l" else AL.CENTER
                if i < len(rows): p.paragraph_format.keep_with_next = True
                self.runs(p, str(v), size, bold=(i == 0 or (i - 1) in bold_rows))
                if i == 0:
                    c._tc.get_or_add_tcPr().append(parse_xml('<w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:bottom w:val="single" w:sz="4" w:color="000000"/></w:tcBorders>'))
        self.runs(self._p(AL.LEFT, 2, 8), note or "", 7)

    def refs(self, xs):
        for i, x in enumerate(xs, 1):
            p = self._p(); f = p.paragraph_format; f.left_indent, f.first_line_indent = Inches(0.28), Inches(-0.28)
            f.tab_stops.add_tab_stop(Inches(0.28)); self.runs(p, f"[{i}]\t{x}", 8)

    def save(self, path): self.d.save(path)
