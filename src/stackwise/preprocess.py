"""Text preprocessing utilities for StackWise."""

import re
from typing import List

from bs4 import BeautifulSoup


def split_post_body(body_html: str) -> tuple[str, str]:
    """Extract case-preserving prose and code from a Stack Overflow post."""
    soup = BeautifulSoup(body_html, "html.parser")
    for element in soup.find_all(["script", "style"]):
        element.decompose()

    snippets = []
    for element in soup.find_all(["pre", "code"]):
        if element.parent is None:
            continue
        snippets.append(element.get_text())
        element.decompose()

    prose = " ".join(soup.get_text(" ", strip=True).split())
    return prose, "\n\n".join(snippets)


def normalize_text(text: str) -> str:
    """Normalize raw Stack Overflow text for downstream NLP tasks."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Simple tokenization for source code and text snippets."""
    normalized = normalize_text(text)
    return re.findall(r"[a-z0-9_]+", normalized)
