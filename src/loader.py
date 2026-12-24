import hashlib
import logging
from pathlib import Path
from slugify import slugify
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from langchain_core.documents import Document


logging.getLogger("pypdf").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MARKDOWN_DIR = DATA_DIR / "markdown"


_file_to_md_converter = None


def file_hash(file_path):
    """Hash a file so identical PDF copies can be skipped."""
    with file_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    return digest.hexdigest()


def find_unique_files():
    """Use every PDF in data/, plus the parent CGAIP brochure if it is unique."""
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    htmls = sorted(DATA_DIR.glob("*.html")) + sorted(DATA_DIR.glob("*.htm"))

    unique = []
    seen = set()
    for path in pdfs + htmls:
        digest = file_hash(path)
        if digest not in seen:
            seen.add(digest)
            unique.append(path)

    if len(unique) == 0:
        raise FileNotFoundError(f"No PDF or HTML files found in {DATA_DIR}")
    return unique


def make_safe_filename(file_path: Path) -> str:
    """Slugify only the stem so ".pdf" or ".html" stays a real extension"""

    safe_stem = slugify(file_path.stem)
    return safe_stem

def create_converter() -> DocumentConverter:
  pipeline_options = PdfPipelineOptions(do_ocr=False)

  return DocumentConverter(
      format_options={
          InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
      }
  )

def detect_file_type(file_path: Path | str) -> str:
    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        return "pdf"
    elif suffix in {".html", ".htm"}:
        return "html"
    else:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")

def file_to_documents(file_path):
    """Extract the text layer of one PDF. This project does not use OCR."""
    global _file_to_md_converter
    if not _file_to_md_converter:
        _file_to_md_converter = create_converter()

    file_type = detect_file_type(file_path)
    documents = []
    title = make_safe_filename(Path(file_path))
    markdown_path = MARKDOWN_DIR / f"{title}.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    conv_res = _file_to_md_converter.convert(Path(file_path))
    doc = conv_res.document
    base_metadata = {
                        "source_file": conv_res.input.file.name,
                        "university": Path(file_path).stem.split("_")[0].upper(),
                        "File_data_type": Path(file_path).stem.split("_")[2].upper(),
                        "country": "Canada",
                        "markdown_file": markdown_path.name,
                    }
    if file_type == "pdf":
        for page_no in sorted(doc.pages.keys()):
            page_md = doc.export_to_markdown(page_no=page_no)
            if not page_md.strip():
                continue
            pdf_metadata = base_metadata.copy()
            pdf_metadata["page_number"] = page_no
            pdf_metadata["file_type"] = "pdf"
            documents.append(Document(page_content=page_md, metadata=pdf_metadata))
    elif file_type == "html":
        page_md = doc.export_to_markdown()
        html_metadata = base_metadata.copy()
        html_metadata["file_type"] = "html"
        if page_md.strip():
            documents.append(Document(page_content=page_md, metadata=html_metadata))
    markdown_path.write_text("\n\n".join(doc.page_content for doc in documents), encoding="utf-8")
    return markdown_path, documents


def convert_all_data():
    """Convert PDFs and HTMLs to Markdown"""

    MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in MARKDOWN_DIR.glob("*.md"):
        old_file.unlink()

    all_data_documents = []
    print("Converting PDFs to Markdown (text layer only)...")
    for path in find_unique_files():
        _, documents = file_to_documents(path)
        all_data_documents.extend(documents)

    return all_data_documents