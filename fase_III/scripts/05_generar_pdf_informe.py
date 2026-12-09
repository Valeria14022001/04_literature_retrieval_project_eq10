"""Compila fase_III/informes/informe_fase_III.md en fase_III/informes/informe_proyecto_faseIII.pdf.

Utiliza PyMuPDF (pymupdf.Story) con CSS limpio, tablas estilizadas, imágenes 300 DPI
y numeración automática de páginas en el pie de página.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
MD_PATH = FASE_III / "informes" / "informe_fase_III.md"
PDF_PATH = FASE_III / "informes" / "informe_proyecto_faseIII.pdf"


def inline_md_to_html(text: str) -> str:
    # Restaurar pipes escapados en celdas Markdown antes de escapar HTML
    text = text.replace("\\|", "|")
    # Permitir etiquetas sup/sub simples escritas explícitamente en el Markdown
    text = text.replace("<sup>", "__SUP_OPEN__").replace("</sup>", "__SUP_CLOSE__")
    text = text.replace("<sub>", "__SUB_OPEN__").replace("</sub>", "__SUB_CLOSE__")
    s = html.escape(text)
    s = s.replace("__SUP_OPEN__", "<sup>").replace("__SUP_CLOSE__", "</sup>")
    s = s.replace("__SUB_OPEN__", "<sub>").replace("__SUB_CLOSE__", "</sub>")
    # Código inline
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Negritas y cursivas sin colisión
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    # Fórmulas simples en texto limpio
    s = s.replace("$C_v$", "<i>C</i><sub>v</sub>")
    s = s.replace("$C_{\\text{NPMI}}$", "<i>C</i><sub>NPMI</sub>")
    s = s.replace("$k = 10$", "<i>k</i> = 10")
    s = s.replace("$\\epsilon = 10^{-12}$", "ε = 10<sup>-12</sup>")
    s = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", s)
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

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        # Imagen Markdown: ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            alt, rel_path = m_img.group(1), m_img.group(2)
            img_file = (base_dir / rel_path).resolve()
            if img_file.exists():
                out.append(
                    f'<div class="figure">'
                    f'<img src="{img_file.name}" style="width:100%;"/>'
                    f'<p class="caption"><b>Figura.</b> {html.escape(alt)}</p>'
                    f'</div>'
                )
            i += 1
            continue

        # Encabezados
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{inline_md_to_html(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        # Tabla Markdown (respetando \| escapados dentro de celdas y evitando bug thead en PyMuPDF Story)
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            headers = [c.strip() for c in re.split(r"(?<!\\)\|", stripped.strip("|"))]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                rows.append(cells)
                i += 1
            tbl = ["<table><tbody><tr class='hdr'>"]
            for h in headers:
                tbl.append(f"<th>{inline_md_to_html(h)}</th>")
            tbl.append("</tr>")
            for idx_r, r in enumerate(rows):
                cls = "even" if idx_r % 2 == 1 else "odd"
                tbl.append(f"<tr class='{cls}'>")
                for c in r:
                    tbl.append(f"<td>{inline_md_to_html(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        # Lista no ordenada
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

        # Lista ordenada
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
        line-height: 1.42;
        color: #1e293b;
    }
    h1 {
        font-size: 16pt;
        color: #0f172a;
        border-bottom: 2px solid #1d4ed8;
        padding-bottom: 6px;
        margin-top: 0;
        margin-bottom: 8px;
    }
    h2 {
        font-size: 12pt;
        color: #1d4ed8;
        margin-top: 14px;
        margin-bottom: 5px;
        border-bottom: 0.7px solid #cbd5e1;
        padding-bottom: 2px;
    }
    h3 {
        font-size: 10.2pt;
        color: #0f172a;
        margin-top: 10px;
        margin-bottom: 4px;
    }
    p {
        margin-top: 3px;
        margin-bottom: 6px;
        text-align: justify;
    }
    ul, ol {
        margin-top: 3px;
        margin-bottom: 6px;
        padding-left: 18px;
    }
    li {
        margin-bottom: 3px;
    }
    table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin-top: 6px;
        margin-bottom: 9px;
        font-size: 7.7pt;
        border: 0.6px solid #cbd5e1;
    }
    th {
        color: #0f172a;
        font-weight: bold;
        text-align: left;
        padding: 4.5px 5px;
        border-bottom: 1.4px solid #1e3a8a;
        border-right: 0.5px solid #cbd5e1;
    }
    td {
        padding: 3.5px 5px;
        border-bottom: 0.5px solid #e2e8f0;
        border-right: 0.5px solid #e2e8f0;
        vertical-align: top;
    }
    tr.hdr code {
        background-color: #f1f5f9;
        color: #0f172a;
    }
    code {
        font-family: monospace;
        font-size: 8.1pt;
        background-color: #f1f5f9;
        padding: 1px 3px;
    }
    pre {
        background-color: #f1f5f9;
        border: 0.6px solid #cbd5e1;
        padding: 6px 8px;
        font-size: 7.6pt;
        line-height: 1.32;
        margin: 6px 0;
    }
    .figure {
        margin-top: 8px;
        margin-bottom: 10px;
        text-align: center;
    }
    .caption {
        font-size: 8pt;
        color: #475569;
        text-align: center;
        margin-top: 3px;
    }
    hr {
        border: none;
        border-top: 0.8px solid #cbd5e1;
        margin: 8px 0;
    }
    """

    full_html = f"<!doctype html><html lang='es'><head><meta charset='utf-8'></head><body>{body_html}</body></html>"
    archive = pymupdf.Archive(str(FASE_III / "resultados" / "visualizaciones"))
    story = pymupdf.Story(html=full_html, user_css=css, archive=archive)

    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (42, 42, -42, -48)

    import io

    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    page_num = 0
    while more:
        page_num += 1
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # Añadir pie de página numerado limpio con PyMuPDF
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    total = len(doc)
    for idx, page in enumerate(doc, 1):
        footer = f"IPN - ESCOM - PLN 6AM1 - Equipo 10 | Proyecto Fase III   |   Pagina {idx} de {total}"
        rect = pymupdf.Rect(42, mediabox.height - 32, mediabox.width - 42, mediabox.height - 16)
        page.insert_textbox(rect, footer, fontsize=7.5, color=(0.35, 0.42, 0.50), align=pymupdf.TEXT_ALIGN_CENTER)
    doc.save(str(PDF_PATH), deflate=True, garbage=3)
    doc.close()
    tmp_leftover = PDF_PATH.with_suffix(".tmp.pdf")
    if tmp_leftover.exists():
        tmp_leftover.unlink(missing_ok=True)
    print(f"PDF compilado correctamente: {PDF_PATH} ({total} páginas, {PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    try:
        compilar_pdf()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
