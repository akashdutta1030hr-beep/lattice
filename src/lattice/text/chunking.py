from __future__ import annotations

_SEPARATORS = ("\n\n", "\n", ". ", " ")


def split_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Recursive character splitter with overlap.

    Prefers paragraph, then line, then sentence, then word boundaries so chunks
    stay semantically coherent — the usual production default before tokens.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    return _split(text, chunk_size, overlap)


def _split(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    for sep in _SEPARATORS:
        if sep in text:
            pieces = text.split(sep)
            rebuilt: list[str] = []
            buf = ""
            for piece in pieces:
                candidate = piece if not buf else buf + sep + piece
                if len(candidate) <= chunk_size:
                    buf = candidate
                    continue
                if buf:
                    rebuilt.extend(_split(buf, chunk_size, overlap))
                buf = piece
            if buf:
                rebuilt.extend(_split(buf, chunk_size, overlap))
            return _apply_overlap(rebuilt, overlap)
    # hard wrap as last resort
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
    return [c.strip() for c in chunks if c.strip()]


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap == 0 or len(chunks) <= 1:
        return [c.strip() for c in chunks if c.strip()]
    out: list[str] = []
    prev_tail = ""
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if prev_tail:
            merged = (prev_tail + " " + chunk).strip()
            out.append(merged)
        else:
            out.append(chunk)
        prev_tail = chunk[-overlap:] if len(chunk) > overlap else chunk
    return out
