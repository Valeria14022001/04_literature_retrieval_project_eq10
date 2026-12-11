"""Genera fase_III/informes/informe_proyecto_faseIII.docx desde informe_fase_III.md.

Produce un documento Word (.docx) limpio y totalmente editable usando estilos
nativos de Word (Heading 1/2/3, Normal, List Bullet, Table Grid) e imagenes
insertadas a tamaño editable, para que el usuario pueda aplicarle su propio formato.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
MD_PATH = FASE_III / "informes" / "informe_fase_III.md"
DOCX_PATH = FASE_III / "informes" / "informe_proyecto_faseIII.docx"

INLINE_TOKEN_RE = re.compile(
    r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|<sup>[^<]+</sup>|<sub>[^<]+</sub>)"
)


def add_inline_runs(paragraph, text: str, force_bold: bool = False) -> None:
    """Agrega runs al parrafo interpretando negritas, cursivas, codigo, sup y sub."""
    text = text.replace("\\|", "|")
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos : m.start()])
            if force_bold:
                run.bold = True
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            run.font.name = "Consolas"
            if force_bold:
                run.bold = True
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_inline_runs(paragraph, inner, force_bold=True)
        elif tok.startswith("*") and tok.endswith("*"):
            run = paragraph.add_run(tok[1:-1])
            run.italic = True
            if force_bold:
                run.bold = True
        elif tok.startswith("<sup>") and tok.endswith("</sup>"):
            run = paragraph.add_run(tok[5:-6])
            run.font.superscript = True
            if force_bold:
                run.bold = True
        elif tok.startswith("<sub>") and tok.endswith("</sub>"):
            run = paragraph.add_run(tok[5:-6])
            run.font.subscript = True
            if force_bold:
                run.bold = True
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        if force_bold:
            run.bold = True


def set_repeat_table_header(row) -> None:
    """Marca la fila de encabezado para que Word la repita si la tabla cruza de pagina."""
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tr_pr.append(tbl_header)


def generar_docx() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    lines = md_text.splitlines()
    base_dir = MD_PATH.parent

    doc = Document()

    # Configurar pagina tamaño Carta con margenes estandar de 1 pulgada
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Fuente base limpia (Calibri 11pt, facil de cambiar con estilos en Word)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    i = 0
    in_code = False
    code_buf: list[str] = []

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        # Bloques de codigo
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(6)
                run = p.add_run("\n".join(code_buf))
                run.font.name = "Consolas"
                run.font.size = Pt(8.5)
                in_code = False
            i += 1
            continue

        if in_code:
            code_buf.append(raw_line)
            i += 1
            continue

        # Ignorar lineas vacias, separadores horizontales y saltos forzados de PDF
        if not stripped or stripped == "---" or stripped == "<!-- pagebreak -->":
            i += 1
            continue

        # Imagenes
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, rel_path = m_img.group(1), m_img.group(2)
            img_file = (base_dir / rel_path).resolve()
            if img_file.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(img_file), width=Inches(6.0))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(8)
                run_cap = p_cap.add_run(f"Figura. {alt}")
                run_cap.italic = True
                run_cap.font.size = Pt(9.5)
            i += 1
            continue

        # Encabezados (#, ##, ###)
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            title_text = m_h.group(2)
            if lvl == 1:
                p = doc.add_heading(level=0)
            else:
                p = doc.add_heading(level=min(lvl - 1, 3))
            add_inline_runs(p, title_text)
            i += 1
            continue

        # Tablas Markdown
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and lines[i + 1].strip().startswith("|")
            and "---" in lines[i + 1]
        ):
            headers = [c.strip() for c in re.split(r"(?<!\\)\|", stripped.strip("|"))]
            aligns = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i + 1].strip().strip("|"))]
            is_right = [a.endswith(":") and not a.startswith(":") for a in aligns]
            i += 2
            rows_data: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                rows_data.append(cells)
                i += 1

            table = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER

            # Fila de encabezados
            hdr_row = table.rows[0]
            set_repeat_table_header(hdr_row)
            for idx_col, h_text in enumerate(headers):
                cell = hdr_row.cells[idx_col]
                p = cell.paragraphs[0]
                if idx_col < len(is_right) and is_right[idx_col]:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                add_inline_runs(p, h_text, force_bold=True)
                for r in p.runs:
                    r.font.size = Pt(9.5)

            # Filas de datos
            for r_idx, r_vals in enumerate(rows_data, start=1):
                row_cells = table.rows[r_idx].cells
                for idx_col, val in enumerate(r_vals):
                    if idx_col >= len(row_cells):
                        break
                    p = row_cells[idx_col].paragraphs[0]
                    if idx_col < len(is_right) and is_right[idx_col]:
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    add_inline_runs(p, val)
                    for r in p.runs:
                        r.font.size = Pt(9.5)

            # Espacio despues de tabla
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(4)
            continue

        # Vinetas
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_runs(p, stripped[2:])
            i += 1
            continue

        # Listas numeradas
        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ol:
            p = doc.add_paragraph(style="List Number")
            add_inline_runs(p, m_ol.group(1))
            i += 1
            continue

        # Parrafo normal
        p = doc.add_paragraph()
        add_inline_runs(p, stripped)
        i += 1

    doc.save(str(DOCX_PATH))
    print(f"DOCX generado: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    try:
        generar_docx()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
