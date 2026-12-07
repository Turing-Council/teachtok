"""Turn the user's input (pasted text, an uploaded file or a link) into plain text."""

import io
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx
from pypdf import PdfReader

from . import config

MIN_CHARS = 80
MAX_FETCH_BYTES = 15 * 1024 * 1024


class InputError(ValueError):
    """Bad input the user can fix; the message is shown in the UI."""


def clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    text = text.strip()
    if len(text) < MIN_CHARS:
        raise InputError("That's too little text to teach from. Give it at least a paragraph or two.")
    return text[: config.MAX_SOURCE_CHARS]


def pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        raise InputError(f"Couldn't read that PDF ({type(e).__name__}).") from e
    if len(text.strip()) < MIN_CHARS:
        raise InputError("That PDF has no selectable text (scanned slides?). Paste the text instead.")
    return text


def from_file(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        return clean(pdf_text(data))
    if name.endswith((".txt", ".md", ".markdown", ".tex", ".csv")):
        return clean(data.decode("utf-8", errors="replace"))
    raise InputError("Upload a .pdf, .txt or .md file.")


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "button"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "pre"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    return "".join(p.parts)


def _check_public_host(url: str) -> None:
    """Refuse links to the server's own network (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise InputError("Links must start with http:// or https://.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise InputError("Couldn't find that website. Check the link.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise InputError("That link points to a private address.")


def from_url(url: str) -> str:
    url = url.strip()
    # shortcut: DNS-rebinding between the check and the fetch is not covered; fine behind Access, upgrade
    # to a pinned-IP transport if this ever becomes public.
    with httpx.Client(timeout=20, follow_redirects=False, headers={"User-Agent": "TeachTok/0.1"}) as client:
        for _ in range(5):
            _check_public_host(url)
            with client.stream("GET", url) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers.get("location", ""))
                    continue
                if r.status_code >= 400:
                    raise InputError(f"That page answered with an error ({r.status_code}).")
                data = b""
                for chunk in r.iter_bytes():
                    data += chunk
                    if len(data) > MAX_FETCH_BYTES:
                        raise InputError("That page is too big (over 15 MB).")
                ctype = r.headers.get("content-type", "").lower()
                break
        else:
            raise InputError("Too many redirects.")
    if "pdf" in ctype or data[:5] == b"%PDF-":
        return clean(pdf_text(data))
    text = data.decode(r.encoding or "utf-8", errors="replace")
    if "html" in ctype or "<html" in text[:2000].lower():
        text = html_text(text)
    try:
        return clean(text)
    except InputError:
        raise InputError(
            "Couldn't find readable text on that page (it may need a login or JavaScript). "
            "Paste the text instead."
        ) from None
