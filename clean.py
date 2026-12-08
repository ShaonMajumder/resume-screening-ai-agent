from io import BytesIO
import re
from bs4 import BeautifulSoup, Comment
from pypdf import PdfReader


def _normalize_extracted_text(raw_text: str, max_chars: int | None = None) -> str:
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    non_empty = [line for line in lines if line]
    cleaned = "\n".join(non_empty).strip()

    if max_chars is not None and max_chars > 0:
        return cleaned[:max_chars]
    return cleaned


def html_bytes_to_clean_text(raw_bytes: bytes, max_chars: int | None = None) -> str:
    html_str = raw_bytes.decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html_str, "html.parser")

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag in soup(["style", "script", "head", "meta", "link", "svg", "noscript"]):
        tag.decompose()

    raw_text = soup.get_text("\n", strip=True)
    return _normalize_extracted_text(raw_text, max_chars=max_chars)


def pdf_bytes_to_clean_text(raw_bytes: bytes, max_chars: int | None = None) -> str:
    reader = PdfReader(BytesIO(raw_bytes))
    pages = [(page.extract_text() or "") for page in reader.pages]
    raw_text = "\n".join(pages)
    return _normalize_extracted_text(raw_text, max_chars=max_chars)


def extract_clean_document(filename: str, raw_bytes: bytes, max_chars: int | None = None) -> str:
    lower = (filename or "").lower()
    if lower.endswith((".html", ".htm")):
        return html_bytes_to_clean_text(raw_bytes, max_chars=max_chars)
    if lower.endswith(".pdf"):
        return pdf_bytes_to_clean_text(raw_bytes, max_chars=max_chars)

    raw_text = raw_bytes.decode("utf-8", errors="ignore")
    return _normalize_extracted_text(raw_text, max_chars=max_chars)
