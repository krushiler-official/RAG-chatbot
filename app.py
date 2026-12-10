import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage

load_dotenv()

CHROMA_DIR = "chroma-db"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Document Chatbot")

# ── Session state ──────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "db_ready" not in st.session_state:
    st.session_state.db_ready = Path(CHROMA_DIR).exists()

# ── Cached resources ───────────────────────────────────────────
@st.cache_resource
def get_embedding_model():
    model_path = Path(__file__).parent / "models" / "all-MiniLM-L6-v2"
    model_name = (
        str(model_path)
        if model_path.is_dir()
        else "sentence-transformers/all-MiniLM-L6-v2"
    )
    return HuggingFaceEmbeddings(model_name=model_name)

@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

@st.cache_resource
def get_vectorstore():
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model()
    )

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful AI assistant.\n\n"
     "Answer directly and clearly using ONLY the provided context.\n"
     "If the answer is not present in the context, say: "
     "\"I could not find the answer in the document.\"\n"
     "Format answers in clean, readable Markdown. Use headings or bullets only when helpful.\n"
     "Never include raw response structures or internal metadata."),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
])

# ── Sidebar – PDF upload & DB creation ────────────────────────
with st.sidebar:
    st.header("📄 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF(s)", type="pdf", accept_multiple_files=True
    )

    if st.button("Build / Update Vector DB", disabled=not uploaded_files):
        all_chunks = []
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

        with st.spinner("Processing PDFs…"):
            for uploaded_file in uploaded_files:
                reader = PdfReader(uploaded_file)
                docs = [
                    Document(
                        page_content=page.extract_text() or "",
                        metadata={"source": uploaded_file.name, "page": i + 1},
                    )
                    for i, page in enumerate(reader.pages)
                ]
                all_chunks.extend(splitter.split_documents(docs))

            Chroma.from_documents(
                documents=all_chunks,
                embedding=get_embedding_model(),
                persist_directory=CHROMA_DIR,
            )

        st.cache_resource.clear()
        st.session_state.db_ready = True
        st.success(f"✅ Indexed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.caption("Vector DB status: " + ("✅ Ready" if st.session_state.db_ready else "❌ Not built yet"))

# ── Chat area ──────────────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        content = msg["content"]
        if isinstance(content, list):
            content = AIMessage(content=content).text
        st.markdown(content)

if not st.session_state.db_ready:
    st.info("👈 Upload PDF(s) and click **Build / Update Vector DB** to get started.")
else:
    if query := st.chat_input("Ask something about your documents…"):
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                vectorstore = get_vectorstore()
                retriever = vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
                )
                docs = retriever.invoke(query)
                context = "\n\n".join(doc.page_content for doc in docs)
                final_prompt = PROMPT.invoke({"context": context, "question": query})
                response = get_llm().invoke(final_prompt)

            response_text = response.text
            st.markdown(response_text)
            st.session_state.chat_history.append({"role": "assistant", "content": response_text})

            with st.expander("📚 Source chunks used"):
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}** — `{doc.metadata.get('source', 'unknown')}` p.{doc.metadata.get('page', '?')}")
                    st.caption(doc.page_content[:300] + "…")