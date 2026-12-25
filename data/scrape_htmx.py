"""
Scraper and Chunking Engine for HTMX Official Documentation.

Source: https://htmx.org (docs, reference, quirks, essays, examples)
License: 0BSD (Zero-Clause BSD - fully permissive public domain open-source).

This script:
1. Fetches the core official documentation (`docs/` and `reference/`) first,
   preserving chunks `htmx_1`..`htmx_77` identically so existing question mappings stay valid.
2. Fetches additional official `htmx.org` pages (essays, quirks, migration guide)
   to reach 100 controlled chunks in `data/chunks/htmx.json` and build scaled sets
   in `data/scaled/htmx_*.json`.
3. Preserves curated `data/questions/htmx_questions.json` if already present
   (pass --rebuild-questions only if you want to regenerate template questions).
"""

import re
import sys
import json
import urllib.request
from pathlib import Path
from html.parser import HTMLParser

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_DIR = BASE_DIR / "data" / "chunks"
QUESTIONS_DIR = BASE_DIR / "data" / "questions"
SCALED_DIR = BASE_DIR / "data" / "scaled"

CORE_URLS = [
    "https://htmx.org/docs/",
    "https://htmx.org/reference/",
]

EXTRA_URLS = [
    "https://htmx.org/quirks/",
    "https://htmx.org/migration-guide-htmx-1/",
    "https://htmx.org/essays/locality-of-behaviour/",
    "https://htmx.org/essays/hypermedia-apis-vs-data-apis/",
    "https://htmx.org/essays/when-to-use-hypermedia/",
    "https://htmx.org/essays/a-real-world-react-to-htmx-port/",
    "https://htmx.org/essays/hateoas/",
    "https://htmx.org/essays/why-tendrils-matter/",
    "https://htmx.org/essays/no-build-step/",
    "https://htmx.org/examples/",
]


class SimpleHTMLTextExtractor(HTMLParser):
    """Clean HTML to semantic text segments while dropping script/style/nav tags."""
    def __init__(self):
        super().__init__()
        self.text_blocks = []
        self.skip = False
        self.skip_tags = {"script", "style", "nav", "footer", "header"}

    def handle_starttag(self, tag, attrs):
        if tag.lower() in self.skip_tags:
            self.skip = True

    def handle_endtag(self, tag):
        if tag.lower() in self.skip_tags:
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            text = data.strip()
            if text:
                self.text_blocks.append(text)


def fetch_page_text(url: str) -> str:
    """Fetch HTML and extract visible text cleanly."""
    print(f"Fetching: {url}...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ZeroVectorResearchBench/1.0 (Academic Benchmark)"}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        html = response.read().decode("utf-8", errors="ignore")

    parser = SimpleHTMLTextExtractor()
    parser.feed(html)
    return "\n".join(parser.text_blocks)


def segment_into_chunks(raw_text: str, target_words: int = 180) -> list:
    """Split raw text into natural 150-250 word semantic chunks."""
    paragraphs = raw_text.split("\n")
    chunks = []
    current_chunk = []
    current_word_count = 0

    for para in paragraphs:
        words = para.split()
        if not words:
            continue

        current_chunk.append(para)
        current_word_count += len(words)

        if current_word_count >= target_words:
            chunk_body = " ".join(current_chunk).strip()
            chunk_body = re.sub(r"\s+", " ", chunk_body)
            if len(chunk_body.split()) >= 50:
                chunks.append(chunk_body)
            current_chunk = []
            current_word_count = 0

    if current_chunk:
        chunk_body = " ".join(current_chunk).strip()
        chunk_body = re.sub(r"\s+", " ", chunk_body)
        if len(chunk_body.split()) >= 50:
            chunks.append(chunk_body)

    return chunks


def fetch_chunk_group(urls: list) -> list:
    combined = ""
    for u in urls:
        try:
            combined += fetch_page_text(u) + "\n\n"
        except Exception as e:
            print(f"  [WARN] Failed to fetch {u}: {e}")
    return segment_into_chunks(combined, target_words=180) if combined.strip() else []


def build_htmx_dataset():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    SCALED_DIR.mkdir(parents=True, exist_ok=True)

    # Keep existing htmx_1..htmx_77 untouched if already saved so question IDs stay 100% aligned
    output_chunks_file = CHUNKS_DIR / "htmx.json"
    core_chunks = []
    if output_chunks_file.exists():
        with open(output_chunks_file, "r", encoding="utf-8") as f:
            existing = json.load(f).get("chunks", [])
        if len(existing) >= 77:
            core_chunks = [c["text"] for c in existing[:77]]
            print(f"Preserved {len(core_chunks)} existing core chunks (htmx_1..htmx_77).")

    if not core_chunks:
        core_chunks = fetch_chunk_group(CORE_URLS)
        print(f"Extracted {len(core_chunks)} core chunks from docs + reference.")

    extra_chunks = fetch_chunk_group(EXTRA_URLS)
    print(f"Extracted {len(extra_chunks)} additional chunks from htmx.org essays/quirks/examples.")

    all_texts = core_chunks + extra_chunks
    all_chunks_data = [
        {"id": f"htmx_{i+1}", "text": text}
        for i, text in enumerate(all_texts)
    ]

    # Save exact 100-chunk controlled dataset (or max available if <100)
    final_100 = all_chunks_data[:100]
    with open(output_chunks_file, "w", encoding="utf-8") as f:
        json.dump({"dataset": "htmx", "total_chunks": len(final_100), "chunks": final_100}, f, indent=2)

    print(f"[SUCCESS] Saved {len(final_100)} chunks to {output_chunks_file.name}")

    # Build scaled files for htmx (50, 100, and larger sizes up to available chunks)
    for size in [50, 100, 250]:
        if len(all_chunks_data) >= size:
            scaled_file = SCALED_DIR / f"htmx_{size}.json"
            with open(scaled_file, "w", encoding="utf-8") as f:
                json.dump({"dataset": "htmx", "size": size, "chunks": all_chunks_data[:size]}, f, indent=2)
            print(f"Generated {scaled_file.name} ({size} chunks)")

    questions_file = QUESTIONS_DIR / "htmx_questions.json"
    if questions_file.exists() and "--rebuild-questions" not in sys.argv:
        print(f"Keeping existing curated questions at {questions_file.name}")
    else:
        print(f"[WARN] {questions_file.name} not found. Run question curation or restore from repo.")


if __name__ == "__main__":
    build_htmx_dataset()
