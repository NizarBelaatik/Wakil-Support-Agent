"""Split policy Markdown files into citable chunks.

Expected format:
    ## 3. Refunds                <- section
    ### 3.2 Automatic refunds    <- subsection (one chunk each)

A section with no subsections becomes one chunk. Every chunk keeps its
section number so answers can cite it (requirement F5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{2,3})\s+(\d+(?:\.\d+)*)\.?\s+(.+?)\s*$")
LANG_FROM_FILENAME = re.compile(r"_([a-z]{2})\.md$")


@dataclass(frozen=True)
class Chunk:
    source: str
    lang: str
    section_id: str
    section_title: str
    text: str


def chunk_markdown(markdown: str, source: str, lang: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    parent_title = ""
    current: tuple[str, str] | None = None  # (section_id, title)
    buffer: list[str] = []

    def flush() -> None:
        if current is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        section_id, title = current
        full_title = title if title == parent_title else f"{parent_title} > {title}"
        chunks.append(
            Chunk(
                source=source,
                lang=lang,
                section_id=section_id,
                section_title=full_title,
                text=f"{full_title}\n{body}",
            )
        )

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if not match:
            if current is not None:
                buffer.append(line)
            continue
        level, section_id, title = match.groups()
        flush()
        buffer = []
        if level == "##":
            parent_title = title
        current = (section_id, title)
    flush()
    # A "##" intro paragraph before its "###" children becomes its own chunk: the overview.
    return chunks


def load_policy_chunks(policies_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(policies_dir.glob("*.md")):
        lang_match = LANG_FROM_FILENAME.search(path.name)
        if not lang_match:
            continue  # README and other non-policy files
        chunks.extend(
            chunk_markdown(path.read_text(encoding="utf-8"), path.name, lang_match.group(1))
        )
    return chunks
