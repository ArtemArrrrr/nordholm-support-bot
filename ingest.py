"""Reads knowledge_base.md, splits it into Q&A chunks, embeds them,
and stores the chunks + embeddings in a local file (store.npz).

Run this once (and again any time knowledge_base.md changes):
    python ingest.py
"""
import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

EMBED_MODEL = "text-embedding-3-small"
STORE_PATH = "store.npz"


def load_chunks(path: str) -> list[dict]:
    """Split the markdown FAQ into one chunk per Q/A pair, keeping the section heading."""
    text = open(path, encoding="utf-8").read()
    section = "General"
    chunks = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("## "):
            section = block[3:].strip()
            continue
        if block.startswith("Q:"):
            chunks.append({"section": section, "text": block})
    return chunks


def main():
    chunks = load_chunks("knowledge_base.md")
    print(f"Loaded {len(chunks)} Q&A chunks from knowledge_base.md")

    texts = [c["text"] for c in chunks]
    embeddings = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend([e.embedding for e in resp.data])

    embeddings = np.array(embeddings, dtype=np.float32)
    np.savez(STORE_PATH, embeddings=embeddings, texts=np.array(texts, dtype=object))
    print(f"Stored {len(chunks)} chunks + embeddings in {STORE_PATH}")


if __name__ == "__main__":
    main()
