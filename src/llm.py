from __future__ import annotations

import os
from typing import Iterable

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.config import DEFAULT_GROQ_MODEL

load_dotenv()


def get_chat_model(model_name: str | None = None, temperature: float = 0.1):
    """Return ChatGroq only when a real API key is present; otherwise stay offline."""
    if not os.getenv("GROQ_API_KEY"):
        return None

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name or DEFAULT_GROQ_MODEL,
        temperature=temperature,
        max_tokens=700,
    )


def format_context(documents: Iterable[Document]) -> str:
    blocks: list[str] = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page")
        page_note = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Source {index}: {source}{page_note}]\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def offline_retrieval_preview(documents: list[Document], tool_note: str) -> str:
    """A transparent, grounded fallback so the project can be opened before API setup."""
    excerpts = []
    for doc in documents[:3]:
        source = doc.metadata.get("source", "unknown source")
        text = " ".join(doc.page_content.split())
        excerpts.append(f"- **{source}:** {text[:420]}{'...' if len(text) > 420 else ''}")

    tool_section = f"\n\n**Workflow tool result:** {tool_note}" if tool_note else ""
    return (
        "**Retrieval-only preview**\n\n"
        "No LLM answer was generated because `GROQ_API_KEY` is not configured. "
        "The workflow still retrieved these grounded passages; add your key in `.env` to enable the LCEL answer chain.\n\n"
        + "\n".join(excerpts)
        + tool_section
    )


def generate_grounded_answer(
    *,
    llm,
    question: str,
    documents: list[Document],
    tool_note: str = "",
) -> str:
    """Run PromptTemplate -> ChatGroq -> StrOutputParser using LCEL."""
    if llm is None:
        return offline_retrieval_preview(documents, tool_note)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful support assistant. Answer only with facts in the supplied context. "
                "If the context is insufficient, say so plainly and recommend human support. "
                "Never claim that an account, payment, order, or refund was changed. "
                "Use concise markdown and finish with a 'Sources used' list containing the source filenames.",
            ),
            (
                "human",
                "Question:\n{question}\n\nSelected workflow tool note:\n{tool_note}\n\nContext:\n{context}",
            ),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke(
            {
                "question": question,
                "tool_note": tool_note or "No additional tool was needed.",
                "context": format_context(documents),
            }
        )
    except Exception as error:  # keep the lab inspectable when an external provider rejects a request
        return (
            "**LLM call failed, so the app switched to a retrieval-only preview.**\n\n"
            f"Provider message: `{type(error).__name__}: {error}`\n\n"
            + offline_retrieval_preview(documents, tool_note)
        )
