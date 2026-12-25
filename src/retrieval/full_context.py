"""
System D: Full-Context Baseline (No Retrieval).

In this baseline, NO retrieval is performed.
Instead, all N chunks of the knowledge base are concatenated into the prompt
and fed directly into the LLM context window.

Properties:
- Recall@3: N/A (100% of chunks are in context)
- Latency: Highest (processing entire corpus on every query)
- Cost: Highest ($$ per 1K queries due to maximum token usage)
- Serves as the upper-bound accuracy ceiling for the LLM
"""

from typing import List, Dict


def build_full_context_prompt(chunks: List[Dict[str, str]], question: str) -> str:
    """Concatenate all chunks into a unified prompt for the generator LLM."""
    context_blocks = []
    for c in chunks:
        cid = c["id"]
        text = c["text"].strip()
        context_blocks.append(f"[{cid}]\n{text}")

    full_context = "\n\n".join(context_blocks)

    prompt = (
        "You are an accurate assistant answering questions strictly based on the provided documents.\n"
        "If the answer cannot be found in the documents, respond: 'I cannot answer based on the provided documents.'\n\n"
        f"--- DOCUMENTS ---\n{full_context}\n--- END OF DOCUMENTS ---\n\n"
        f"Question: {question}\n"
        "Answer (cite chunk IDs in brackets, e.g. [123]):"
    )
    return prompt


def estimate_token_count(text: str) -> int:
    """Approximate token count (1 token ~= 4 chars / 0.75 words)."""
    words = text.split()
    return int(len(words) * 1.3)
