from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "submission" / "docs" / "CIRO_README_Documentation.md"
OUT = ROOT / "submission" / "docs" / "CIRO_README_Documentation.docx"


def add_md_line(doc: Document, line: str) -> None:
    stripped = line.strip()
    if not stripped:
        doc.add_paragraph()
        return
    if stripped.startswith("# "):
        p = doc.add_heading(stripped[2:], level=0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return
    if stripped.startswith("## "):
        doc.add_heading(stripped[3:], level=1)
        return
    if stripped.startswith("### "):
        doc.add_heading(stripped[4:], level=2)
        return
    if stripped.startswith("- "):
        doc.add_paragraph(stripped[2:], style="List Bullet")
        return
    if stripped[0:3].replace(".", "").isdigit() and ". " in stripped[:4]:
        doc.add_paragraph(stripped.split(". ", 1)[1], style="List Number")
        return
    if stripped.startswith("```"):
        return
    doc.add_paragraph(stripped)


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)

    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        add_md_line(doc, line)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()

