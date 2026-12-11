"""Compila fase_III/informes/informe_fase_III.md en fase_III/informes/informe_proyecto_faseIII.pdf.

Formato académico sencillo y limpio: tipografía sobria en negro/gris sobre blanco,
tablas minimalistas sin rellenos pesados, imágenes 300 DPI y numeración de páginas.
"""

from __future__ import annotations

import html
import io
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
MD_PATH = FASE_III / "informes" / "informe_fase_III.md"
PDF_PATH = FASE_III / "informes" / "informe_proyecto_faseIII.pdf"


def inline_md_to_html(text: str) -> str:
    text = text.replace("\\|", "|")
    for tag in ("sup", "sub"):
        text = text.replace(f"<{tag}>", f"__{tag.upper()}_O__").replace(f"</{tag}>", f"__{tag.upper()}_C__")
    s = html.escape(text)
    for tag in ("sup", "sub"):
        s = s.replace(f"__{tag.upper()}_O__", f"<{tag}>").replace(f"__{tag.upper()}_C__", f"</{tag}>")
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    return s


def markdown_to_html(md_text: str, base_dir: Path) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False
    in_code = False
    code_buf: list[str] = []

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            close_lists()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                in_code = False
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "<!-- pagebreak -->":
            close_lists()
            out.append('<div style="page-break-before: always;"></div>')
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            alt, rel_path = m_img.group(1), m_img.group(2)
            img_file = (base_dir / rel_path).resolve()
            if img_file.exists():
                out.append(
                    f'<div class="figure">'
                    f'<img src="{img_file.name}" style="width:82%;"/>'
                    f'<p class="caption">Figura. {html.escape(alt)}</p>'
                    f'</div>'
                )
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{inline_md_to_html(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            headers = [c.strip() for c in re.split(r"(?<!\\)\|", stripped.strip("|"))]
            aligns = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i + 1].strip().strip("|"))]
            is_right = [a.endswith(":") and not a.startswith(":") for a in aligns]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                rows.append(cells)
                i += 1
            tbl = ["<table><tbody><tr>"]
            for idx_col, h in enumerate(headers):
                cls = ' class="num"' if idx_col < len(is_right) and is_right[idx_col] else ""
                tbl.append(f"<th{cls}>{inline_md_to_html(h)}</th>")
            tbl.append("</tr>")
            for r in rows:
                tbl.append("<tr>")
                for idx_col, c in enumerate(r):
                    cls = ' class="num"' if idx_col < len(is_right) and is_right[idx_col] else ""
                    tbl.append(f"<td{cls}>{inline_md_to_html(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        if stripped.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_md_to_html(stripped[2:])}</li>")
            i += 1
            continue

        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_md_to_html(m_ol.group(1))}</li>")
            i += 1
            continue

        close_lists()
        out.append(f"<p>{inline_md_to_html(stripped)}</p>")
        i += 1

    close_lists()
    return "\n".join(out)


def compilar_pdf() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown_to_html(md_text, MD_PATH.parent)

    css = """
    body {
        font-family: sans-serif;
        font-size: 9.2pt;
        line-height: 1.38;
        color: #111111;
    }
    h1 {
        font-size: 13.5pt;
        color: #111111;
        margin-top: 0;
        margin-bottom: 5px;
        border-bottom: 1px solid #333333;
        padding-bottom: 4px;
    }
    h2 {
        font-size: 11pt;
        color: #111111;
        margin-top: 10px;
        margin-bottom: 4px;
        page-break-after: avoid;
    }
    h3 {
        font-size: 9.8pt;
        color: #222222;
        margin-top: 8px;
        margin-bottom: 3px;
        page-break-after: avoid;
    }
    p {
        margin-top: 2px;
        margin-bottom: 5px;
        text-align: left;
    }
    ul, ol {
        margin-top: 2px;
        margin-bottom: 5px;
        padding-left: 16px;
    }
    li {
        margin-bottom: 2.5px;
    }
    table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin-top: 4px;
        margin-bottom: 7px;
        font-size: 7.8pt;
        border-top: 1px solid #333333;
        border-bottom: 1px solid #333333;
    }
    th {
        color: #111111;
        font-weight: bold;
        text-align: left;
        padding: 3.5px 4px;
        border-bottom: 1px solid #333333;
    }
    td {
        padding: 2.8px 4px;
        border-bottom: 0.4px solid #cccccc;
        vertical-align: top;
    }
    th.num, td.num {
        text-align: right;
        white-space: nowrap;
    }
    code {
        font-family: monospace;
        font-size: 8pt;
        color: #111111;
    }
    pre {
        border: 0.6px solid #bbbbbb;
        padding: 5px 7px;
        font-size: 7.4pt;
        line-height: 1.30;
        margin: 4px 0 7px 0;
        white-space: pre-wrap;
        word-wrap: break-word;
    }
    .figure {
        margin-top: 5px;
        margin-bottom: 6px;
        text-align: center;
    }
    .caption {
        font-size: 8pt;
        color: #444444;
        text-align: center;
        margin-top: 2px;
    }
    hr {
        border: none;
        border-top: 0.6px solid #cccccc;
        margin: 6px 0;
    }
    """

    full_html = f"<!doctype html><html lang='es'><head><meta charset='utf-8'></head><body>{body_html}</body></html>"
    archive = pymupdf.Archive(str(FASE_III / "resultados" / "visualizaciones"))
    story = pymupdf.Story(html=full_html, user_css=css, archive=archive)

    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (46, 40, -46, -42)

    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    total = len(doc)
    for idx, page in enumerate(doc, 1):
        footer = f"Equipo 10 - Proyecto Fase III   |   Pagina {idx} de {total}"
        rect = pymupdf.Rect(50, mediabox.height - 32, mediabox.width - 50, mediabox.height - 16)
        page.insert_textbox(rect, footer, fontsize=8, color=(0.35, 0.35, 0.35), align=pymupdf.TEXT_ALIGN_CENTER)
    doc.save(str(PDF_PATH), deflate=True, garbage=3)
    doc.close()
    print(f"PDF compilado: {PDF_PATH} ({total} paginas, {PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    try:
        compilar_pdf()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
