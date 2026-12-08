"""Build docs/PROJECT_REPORT.docx as a native Word document (OOXML).

Written against the Office Open XML format with the standard library only:
no python-docx and no lxml are installed in this environment, and adding
them was not warranted for a single document. Producing the XML directly
also gives exact control over heading numbering, figure/table captions,
the updatable table of contents and the page footer - which a Markdown
conversion could not.
"""
from __future__ import annotations

import os, zipfile
from xml.sax.saxutils import escape
from PIL import Image

OUT = "docs/PROJECT_REPORT.docx"
EMU_PER_PX = 9525
CONTENT_W_EMU = int(6.3 * 914400)      # 6.3 inch text column

media: list[tuple[str, str]] = []      # (rel_id, source path)
_fig_n = [0]
_tab_n = [0]
body: list[str] = []


def p(text="", style=None, align=None, size=None, bold=False, italic=False,
      space_after=120, space_before=0):
    rpr = ""
    if size or bold or italic:
        rpr = "<w:rPr>"
        if bold: rpr += "<w:b/>"
        if italic: rpr += "<w:i/>"
        if size: rpr += f'<w:sz w:val="{int(size*2)}"/><w:szCs w:val="{int(size*2)}"/>'
        rpr += "</w:rPr>"
    ppr = "<w:pPr>"
    if style: ppr += f'<w:pStyle w:val="{style}"/>'
    if align: ppr += f'<w:jc w:val="{align}"/>'
    ppr += f'<w:spacing w:after="{space_after}" w:before="{space_before}" w:line="276" w:lineRule="auto"/>'
    ppr += "</w:pPr>"
    runs = ""
    if text:
        runs = f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    body.append(f"<w:p>{ppr}{runs}</w:p>")


def h1(text): p(text, style="Heading1", space_before=320, space_after=160)
def h2(text): p(text, style="Heading2", space_before=240, space_after=120)


def bullet(text):
    body.append(
        '<w:p><w:pPr><w:pStyle w:val="ListBullet"/><w:numPr><w:ilvl w:val="0"/>'
        '<w:numId w:val="1"/></w:numPr><w:spacing w:after="60"/></w:pPr>'
        f'<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')


def equation(text):
    """Display equation, centred and italic monospace-style."""
    body.append(
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="140"/></w:pPr>'
        f'<w:r><w:rPr><w:i/><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
        f'<w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')


def figure(path: str, caption: str, width_frac=0.82):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    _fig_n[0] += 1
    rid = f"rImg{_fig_n[0]}"
    media.append((rid, path))
    w, h = Image.open(path).size
    cx = int(CONTENT_W_EMU * width_frac)
    cy = int(cx * h / w)
    body.append(
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="160" w:after="60"/></w:pPr>'
        f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{_fig_n[0]}" name="Figure {_fig_n[0]}"/>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{_fig_n[0]}" name="Figure {_fig_n[0]}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    body.append(
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="220"/></w:pPr>'
        f'<w:r><w:rPr><w:i/><w:sz w:val="18"/></w:rPr>'
        f'<w:t xml:space="preserve">Figure {_fig_n[0]}: {escape(caption)}</w:t></w:r></w:p>')
    return _fig_n[0]


def table(headers: list[str], rows: list[list[str]], caption: str, widths=None):
    _tab_n[0] += 1
    body.append(
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="160" w:after="60"/></w:pPr>'
        f'<w:r><w:rPr><w:i/><w:sz w:val="18"/></w:rPr>'
        f'<w:t xml:space="preserve">Table {_tab_n[0]}: {escape(caption)}</w:t></w:r></w:p>')
    n = len(headers)
    widths = widths or [int(9360 / n)] * n
    borders = ('<w:tblBorders>' + "".join(
        f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
        for e in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>')
    xml = ['<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/>' + borders +
           '<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>' +
           "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>']
    def cell(t, w, bold=False, shade=None):
        sh = f'<w:shd w:val="clear" w:fill="{shade}"/>' if shade else ""
        rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + '<w:sz w:val="18"/></w:rPr>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{sh}'
                '<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:after="40" w:before="40"/></w:pPr>'
                f'<w:r>{rpr}<w:t xml:space="preserve">{escape(str(t))}</w:t></w:r></w:p></w:tc>')
    xml.append('<w:tr><w:trPr><w:tblHeader/></w:trPr>' +
               "".join(cell(h, w, True, "E8EEF4") for h, w in zip(headers, widths)) + "</w:tr>")
    for r in rows:
        xml.append("<w:tr>" + "".join(cell(c, w) for c, w in zip(r, widths)) + "</w:tr>")
    xml.append("</w:tbl>")
    body.append("".join(xml))
    body.append('<w:p><w:pPr><w:spacing w:after="180"/></w:pPr></w:p>')
    return _tab_n[0]


def page_break():
    body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')


def toc():
    body.append(
        '<w:p><w:pPr><w:spacing w:after="120"/></w:pPr>'
        '<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
        r'<w:r><w:instrText xml:space="preserve"> TOC \o "1-2" \h \z \u </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r><w:rPr><w:i/><w:sz w:val="20"/></w:rPr>'
        '<w:t xml:space="preserve">Right-click and choose "Update Field" to build the table of contents.</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')


_NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
       'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
       'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_P = "http://schemas.openxmlformats.org/package/2006/relationships"
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml"


def build():
    os.makedirs("docs", exist_ok=True)
    rels = "".join(f'<Relationship Id="{rid}" Type="{_R}/image" Target="media/img{i}.png"/>'
                   for i, (rid, _) in enumerate(media, 1))
    for rid, tgt, typ in (("rStyles", "styles.xml", "styles"),
                          ("rNum", "numbering.xml", "numbering"),
                          ("rFtr", "footer1.xml", "footer"),
                          ("rSet", "settings.xml", "settings")):
        rels += f'<Relationship Id="{rid}" Type="{_R}/{typ}" Target="{tgt}"/>'

    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rFtr"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1418" w:right="1276" w:bottom="1418" w:left="1418" '
            'w:header="709" w:footer="709" w:gutter="0"/></w:sectPr>')
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<w:document {_NS} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
           '<w:body>' + "".join(body) + sect + '</w:body></w:document>')

    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<w:styles xmlns:w="{_W}"><w:docDefaults><w:rPrDefault><w:rPr>'
              '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
              '<w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults>'
              '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
              '<w:name w:val="Normal"/><w:pPr><w:jc w:val="both"/></w:pPr></w:style>'
              '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
              '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
              '<w:pPr><w:keepNext/><w:outlineLvl w:val="0"/><w:jc w:val="left"/>'
              '<w:spacing w:before="320" w:after="160"/></w:pPr>'
              '<w:rPr><w:b/><w:color w:val="1F3864"/><w:sz w:val="30"/></w:rPr></w:style>'
              '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/>'
              '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
              '<w:pPr><w:keepNext/><w:outlineLvl w:val="1"/><w:jc w:val="left"/>'
              '<w:spacing w:before="240" w:after="120"/></w:pPr>'
              '<w:rPr><w:b/><w:color w:val="2E5496"/><w:sz w:val="25"/></w:rPr></w:style>'
              '<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/>'
              '<w:basedOn w:val="Normal"/></w:style></w:styles>')

    numbering = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 f'<w:numbering xmlns:w="{_W}"><w:abstractNum w:abstractNumId="0">'
                 '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
                 '<w:lvlText w:val="\u2022"/><w:lvlJc w:val="left"/>'
                 '<w:pPr><w:ind w:left="454" w:hanging="284"/></w:pPr></w:lvl>'
                 '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
                 '</w:numbering>')

    fld = lambda t: (f'<w:r><w:rPr><w:sz w:val="18"/></w:rPr>{t}</w:r>')
    footer = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<w:ftr xmlns:w="{_W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
              + fld('<w:fldChar w:fldCharType="begin"/>')
              + fld('<w:instrText xml:space="preserve"> PAGE </w:instrText>')
              + fld('<w:fldChar w:fldCharType="separate"/>')
              + fld("<w:t>1</w:t>")
              + fld('<w:fldChar w:fldCharType="end"/>')
              + '</w:p></w:ftr>')

    settings = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:settings xmlns:w="{_W}"><w:updateFields w:val="true"/></w:settings>')

    ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="png" ContentType="image/png"/>'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          f'<Override PartName="/word/document.xml" ContentType="{_CT}.document.main+xml"/>'
          f'<Override PartName="/word/styles.xml" ContentType="{_CT}.styles+xml"/>'
          f'<Override PartName="/word/numbering.xml" ContentType="{_CT}.numbering+xml"/>'
          f'<Override PartName="/word/footer1.xml" ContentType="{_CT}.footer+xml"/>'
          f'<Override PartName="/word/settings.xml" ContentType="{_CT}.settings+xml"/>'
          '</Types>')

    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 f'<Relationships xmlns="{_P}">'
                 f'<Relationship Id="rId1" Type="{_R}/officeDocument" Target="word/document.xml"/>'
                 '</Relationships>')

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/numbering.xml", numbering)
        z.writestr("word/footer1.xml", footer)
        z.writestr("word/settings.xml", settings)
        z.writestr("word/_rels/document.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Relationships xmlns="{_P}">' + rels + "</Relationships>")
        for i, (_, src) in enumerate(media, 1):
            z.write(src, f"word/media/img{i}.png")
    print(f"wrote {OUT}  ({os.path.getsize(OUT)//1024} KB)")
    print(f"  figures embedded: {len(media)} | tables: {_tab_n[0]}")
