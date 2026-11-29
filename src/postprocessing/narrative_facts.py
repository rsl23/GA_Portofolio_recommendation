"""Basic response checks for portfolio narration.

Financial interpretation and supported claims are instructed in the prompt.
"""
import re


def resolve_narrative(text, facts=None, tickers=(), news_sources=None, context=None):
    """Accept prose, including technical terms, and report unusable output."""
    if not isinstance(text, str) or not text.strip():
        return "", ["Respons narasi kosong."]
    issues = []
    if re.search(r"\[\[.*?\]\]", text):
        issues.append("Tulis angka dan nama sumber secara langsung, tanpa penanda internal.")
    # News has its own UI section. Remove a redundant status line without
    # sending an otherwise usable analysis for another model request.
    text = re.sub(
        r"(?im)^[ \t]*(?:berita|konteks berita)[ \t]*:[ \t]*(?:data berita[ \t]+(?:tidak disertakan|tidak tersedia)|"
        r"tidak ada data berita|tidak tersedia)\.?[ \t]*$",
        "", text,
    )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        issues.append("Respons narasi kosong.")
    return text, issues
