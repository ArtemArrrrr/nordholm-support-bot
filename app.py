import os

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4

_store = np.load("store.npz", allow_pickle=True)
STORE_EMBEDDINGS = _store["embeddings"]  # shape (N, dim)
STORE_TEXTS = _store["texts"]  # shape (N,)
STORE_NORMS = np.linalg.norm(STORE_EMBEDDINGS, axis=1)

SYSTEM_PROMPT = """You are the support assistant for Nordholm Home, an online store selling \
candles, ceramics, and home textiles. Answer customer questions using ONLY the context \
snippets provided below — do not use outside knowledge, and do not make anything up.

If the context doesn't contain the answer, say honestly that you don't have that \
information and suggest contacting support@nordholmhome.example. Keep answers short, \
friendly, and to the point — 2-4 sentences unless the question needs a list.

Context:
{context}
"""

app = FastAPI()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


def retrieve_context(query: str) -> str:
    query_embedding = np.array(
        client.embeddings.create(model=EMBED_MODEL, input=[query]).data[0].embedding,
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_embedding)
    similarities = (STORE_EMBEDDINGS @ query_embedding) / (STORE_NORMS * query_norm + 1e-8)
    top_indices = np.argsort(-similarities)[:TOP_K]
    return "\n\n".join(str(STORE_TEXTS[i]) for i in top_indices)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    context = retrieve_context(req.message)
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
            {"role": "user", "content": req.message},
        ],
        temperature=0.3,
    )
    return ChatResponse(reply=completion.choices[0].message.content)


app.mount("/", StaticFiles(directory="static", html=True), name="static")
