"""
Shared helpers for the Word user guide and PowerPoint presentation
generators (review item 5.2/5.3): Word TOC/page-number/caption plumbing
that `python-docx` doesn't expose as a one-line call, kept here once rather
than duplicated between the two doc-specific scripts (there is little
overlap with the presentation side, which is why only the Word helpers
live here so far).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def ensure_caption_style(document: Document) -> None:
    """Add a "Caption" paragraph style if the document's template doesn't
    already carry one (python-docx's default template does not) - italic,
    slightly smaller than body text, matching Word's own built-in Caption
    style closely enough for this document's purposes."""
    styles = document.styles
    if "Caption" in styles:
        return
    caption = styles.add_style("Caption", 1)  # WD_STYLE_TYPE.PARAGRAPH == 1
    caption.base_style = styles["Normal"]
    caption.font.italic = True
    caption.font.size = Pt(10)
    caption.font.color.rgb = None


def add_field(paragraph, field_code: str) -> None:
    """Insert a Word field (e.g. TOC, PAGE, NUMPAGES) into `paragraph` via
    raw OOXML - python-docx has no built-in API for fields, since they are
    evaluated by Word itself on open/print, not by python-docx. This is the
    standard three-run recipe (begin -> instrText -> separate -> value
    placeholder -> end)."""
    run = paragraph.add_run()

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field_code
    run._r.append(instr)

    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)

    # Placeholder text shown until Word recalculates the field (F9, or
    # automatically on open with "update fields on open", set below for TOC).
    placeholder = OxmlElement("w:t")
    placeholder.text = "(field - right-click and choose Update Field, or press F9)"
    run._r.append(placeholder)

    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def add_table_of_contents(document: Document) -> None:
    """A real Word TOC field (levels 1-3, hyperlinked, page numbers), built
    from the document's own Heading 1/2/3 styles - Word populates it
    automatically the first time the document is opened (update-fields-on-
    open is set in `set_update_fields_on_open`), or on a manual F9/right-
    click "Update Field", exactly like a TOC built by hand in Word."""
    heading = document.add_paragraph("Contents")
    heading.style = document.styles["Heading 1"]
    toc_paragraph = document.add_paragraph()
    add_field(toc_paragraph, r'TOC \o "1-3" \h \z \u')
    document.add_page_break()


def set_update_fields_on_open(document: Document) -> None:
    """Sets the document setting that makes Word recalculate every field
    (the TOC, and PAGE/NUMPAGES in the footer) automatically the first time
    the file is opened, so a reader never has to manually refresh the TOC
    to see real section titles and page numbers."""
    settings = document.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)


def add_page_numbers(document: Document) -> None:
    """"Page X of Y" centred in every section's footer, via PAGE/NUMPAGES
    fields (see `add_field`)."""
    for section in document.sections:
        footer = section.footer
        paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run("Page ")
        add_field(paragraph, "PAGE")
        paragraph.add_run(" of ")
        add_field(paragraph, "NUMPAGES")


class CaptionCounter:
    """Running Figure/Table numbering, shared across every caption a
    document adds - a plain counter object rather than a module-level
    global, so a test or a future second document in the same process
    doesn't share state by accident."""

    def __init__(self) -> None:
        self.figure = 0
        self.table = 0

    def add_figure_caption(self, document: Document, text: str) -> None:
        self.figure += 1
        p = document.add_paragraph(f"Figure {self.figure}. {text}", style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def add_table_caption(self, document: Document, text: str) -> None:
        self.table += 1
        p = document.add_paragraph(f"Table {self.table}. {text}", style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_figure(document: Document, counter: CaptionCounter, filename: str, caption: str, width_inches: float = 6.0) -> None:
    """Insert a figure from docs/figures/ with a numbered caption directly
    below it, centred. Raises FileNotFoundError with a clear message (not a
    generic python-docx error) if the figure hasn't been generated yet -
    run scripts/make_demo_data.py and the screenshot step in docs/tools/
    first."""
    from docx.shared import Inches

    path = FIGURES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Figure {filename!r} not found at {path}. Generate docs/figures/ "
            "first (scripts/make_demo_data.py, then the screenshot capture "
            "step) before running this script."
        )
    document.add_picture(str(path), width=Inches(width_inches))
    last_paragraph = document.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    counter.add_figure_caption(document, caption)
