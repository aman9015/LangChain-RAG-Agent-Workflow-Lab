from __future__ import annotations

import shutil
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.config import DEFAULT_GROQ_MODEL, KNOWLEDGE_DIR, UPLOAD_DIR, ensure_directories
from src.ingestion import get_or_create_vectorstore, rebuild_vectorstore
from src.llm import get_chat_model
from src.workflow import build_support_workflow

load_dotenv()
ensure_directories()

st.set_page_config(
    page_title="LangChain RAG & Agent Workflow Lab",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_store():
    return get_or_create_vectorstore()


def refresh_store() -> tuple[object, int]:
    get_store.clear()
    store, chunk_count = rebuild_vectorstore()
    return store, chunk_count


def save_uploaded_files(files) -> int:
    saved = 0
    for uploaded in files:
        destination = UPLOAD_DIR / uploaded.name
        destination.write_bytes(uploaded.getbuffer())
        saved += 1
    return saved


def render_sources(sources: list[dict[str, str]]) -> None:
    if not sources:
        st.info("No retrieved sources were attached to this result.")
        return
    for source in sources:
        with st.expander(f"{source['source']} · {source['location']}"):
            st.write(source["preview"] + ("..." if len(source["preview"]) >= 280 else ""))


st.title("🧠 LangChain RAG & Agent Workflow Lab")
st.caption(
    "A portfolio project that makes prompt templates, LCEL, document loading, Chroma retrieval, safe tool selection, "
    "ticket routing, retry logic, and human escalation visible."
)

with st.sidebar:
    st.header("Configuration")
    groq_model = st.text_input("Groq model", value=DEFAULT_GROQ_MODEL)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1)

    st.divider()
    st.subheader("Knowledge base")
    uploaded_files = st.file_uploader(
        "Add TXT, MD, or PDF files",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if st.button("Ingest uploaded files", use_container_width=True, disabled=not uploaded_files):
        count = save_uploaded_files(uploaded_files)
        # Keep starter knowledge and uploads separate, then copy uploads into the indexed folder.
        for path in UPLOAD_DIR.iterdir():
            if path.is_file() and path.name != ".gitkeep":
                shutil.copy2(path, KNOWLEDGE_DIR / path.name)
        with st.spinner("Chunking files and rebuilding Chroma..."):
            _, chunks = refresh_store()
        st.success(f"Indexed {count} uploaded file(s) into {chunks} chunks.")

    if st.button("Rebuild starter index", use_container_width=True):
        with st.spinner("Rebuilding local Chroma index..."):
            _, chunks = refresh_store()
        st.success(f"Starter knowledge base rebuilt: {chunks} chunks.")

    st.caption(
        "`GROQ_API_KEY` is read from `.env`. Without it, the app uses a clearly-labelled retrieval-only preview."
    )

try:
    vectorstore = get_store()
except Exception as error:
    st.error(f"Could not initialize the local vector store: {type(error).__name__}: {error}")
    st.stop()

llm = get_chat_model(groq_model, temperature)
workflow = build_support_workflow(vectorstore, llm)

tab_overview, tab_agent, tab_lcel, tab_lab = st.tabs(
    ["Project overview", "Ask the agent", "LCEL / Runnable demo", "Workflow map"]
)

with tab_overview:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("What this project proves")
        st.markdown(
            """
- **Prompt engineering:** reusable `ChatPromptTemplate` with explicit grounding rules.
- **LCEL / Runnables:** `prompt | model | StrOutputParser()` is the answer chain.
- **Document loading:** TXT, Markdown, and PDF loaders become LangChain `Document` objects.
- **RAG:** chunks are embedded locally with Hugging Face and stored in persistent Chroma.
- **Agent workflow:** LangGraph routes, selects a safe tool, retrieves evidence, retries weak searches, and escalates risky requests.
- **Safety:** no tool changes an account, submits a ticket, issues a refund, or exposes credentials.
            """
        )
    with right:
        st.subheader("Try these prompts")
        st.code(
            "What is the refund window?\n"
            "I paid $49.99 12 days ago. Am I within the refund window?\n"
            "I cannot log in after resetting my password.\n"
            "Please delete my account."
        )
        st.info("The last prompt demonstrates intentional human escalation.")

with tab_agent:
    st.subheader("Controlled agentic support workflow")
    question = st.text_area(
        "Ask a question",
        placeholder="Example: I paid $49.99 12 days ago. Can I request a refund?",
        height=120,
    )
    run = st.button("Run workflow", type="primary", use_container_width=False)

    if run:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Routing, selecting tools, retrieving evidence, and generating a grounded response..."):
                result = workflow.invoke({"question": question.strip(), "trace": []})

            status = result.get("status", "unknown")
            if status == "answered":
                st.success("Workflow completed with a grounded answer.")
            else:
                st.warning("Workflow stopped for human review.")

            metric_1, metric_2, metric_3, metric_4 = st.columns(4)
            metric_1.metric("Route", result.get("route", "—"))
            metric_2.metric("Tool", result.get("tool_name", "—"))
            metric_3.metric("Evidence score", result.get("evidence_score", 0.0))
            metric_4.metric("Status", status)

            st.markdown(result.get("answer", "No answer returned."))

            with st.expander("Workflow trace", expanded=True):
                for index, item in enumerate(result.get("trace", []), start=1):
                    st.write(f"{index}. {item}")
                if result.get("tool_note"):
                    st.caption(f"Tool note: {result['tool_note']}")

            with st.expander("Retrieved source chunks"):
                render_sources(result.get("sources", []))

with tab_lcel:
    st.subheader("LCEL / Runnable preview")
    st.write("This small runnable shows the shape of a prompt flowing through a LangChain pipeline before an LLM is added.")
    topic = st.text_input("Topic", value="retrieval augmented generation")
    if st.button("Run LCEL preview"):
        prompt = ChatPromptTemplate.from_template(
            "You are a patient AI tutor. Explain {topic} in three concise points for a beginner."
        )
        chain = prompt | RunnableLambda(lambda messages: messages.to_string())
        rendered = chain.invoke({"topic": topic})
        st.code(rendered, language="text")
        st.caption("The production answer chain in `src/llm.py` extends this to: prompt → ChatGroq → StrOutputParser.")

with tab_lab:
    st.subheader("LangGraph path")
    st.code(
        "START → guard_input → route_request → select_tool → retrieve\n"
        "                                        ↘ weak evidence → rewrite_query → retrieve\n"
        "                                        ↘ strong evidence → generate_answer → END\n"
        "guard_input → human_escalation → END (risky account/payment action)",
        language="text",
    )
    st.markdown(
        """
**Why this is agentic but controlled:** the workflow selects a route and safe tool from the request, observes retrieval quality, retries once with a better query, and stops for a person when automation should not act. It does not pretend to execute real refunds, deletions, cancellations, or ticket submissions.
        """
    )
