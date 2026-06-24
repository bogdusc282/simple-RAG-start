"""Streamlit UI for simple RAG start."""

from pathlib import Path

import ollama
import streamlit as st

from rag import DOCUMENT_SOURCE, DOCUMENT_SOURCE_URL, DOCUMENT_USE_CASE, EMBED_MODEL, LLM_MODEL, SimpleRAG

PROJECT_DIR = Path(__file__).parent
AVAILABLE_DOCUMENTS = {
    "input.txt": PROJECT_DIR / "input.txt",
    "input10.txt": PROJECT_DIR / "input10.txt",
}


@st.cache_resource
def get_rag(document_path: str) -> SimpleRAG:
    rag = SimpleRAG(document_path)
    rag.load_and_index()
    return rag


def check_ollama_models() -> list[str]:
    try:
        models = ollama.list()
        return [m["model"] for m in models.get("models", [])]
    except Exception:
        return []


def main() -> None:
    st.set_page_config(page_title="simple RAG start", page_icon="📄", layout="centered")
    st.title("simple RAG start")

    selected_document = st.selectbox(
        "Source document",
        options=list(AVAILABLE_DOCUMENTS.keys()),
    )
    document_path = AVAILABLE_DOCUMENTS[selected_document]

    st.caption(f"Document: `{document_path.name}` · LLM: `{LLM_MODEL}` · Embeddings: `{EMBED_MODEL}`")
    st.markdown(
        f"**Source:** {DOCUMENT_SOURCE}  \n"
        f"**Use case:** {DOCUMENT_USE_CASE}  \n"
        f"[3GPP specification portal]({DOCUMENT_SOURCE_URL})"
    )

    available = check_ollama_models()
    missing = []
    for model in (LLM_MODEL, EMBED_MODEL):
        if not any(m == model or m.startswith(f"{model}:") for m in available):
            missing.append(model)

    if missing:
        st.error(
            "Missing Ollama models. Pull them first:\n\n"
            + "\n".join(f"`ollama pull {m}`" for m in missing)
        )
        st.stop()

    with st.spinner("Loading and indexing document..."):
        try:
            rag = get_rag(str(document_path))
        except Exception as exc:
            st.error(f"Failed to index document: {exc}")
            st.stop()

    st.success(f"Indexed **{len(rag.chunks)}** chunks from `{document_path.name}`")

    with st.expander("Preview source document"):
        st.text(document_path.read_text(encoding="utf-8")[:2000] + "...")

    question = st.text_input(
        "Ask a question about the document",
        placeholder="e.g. What computing node was selected for AI training?",
    )

    top_k = st.slider("Number of context chunks", min_value=1, max_value=5, value=3)

    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Searching and generating answer..."):
            try:
                answer, results = rag.query(question.strip(), top_k=top_k)
            except Exception as exc:
                st.error(f"Query failed: {exc}")
                st.stop()

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved context")
        for i, result in enumerate(results, start=1):
            st.markdown(f"**Chunk {i}** (score: {result.score:.3f})")
            st.text(result.chunk.text)


if __name__ == "__main__":
    main()
