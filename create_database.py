#load pdf
#split into cunks
#create embeddings
#store into chroma
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

loader = Path(__file__).parent / "document loader" / "GRU.pdf"
reader = PdfReader(str(loader))
docs = [
    Document(
        page_content=page.extract_text() or "",
        metadata={"source": str(loader), "page": page_number},
    )
    for page_number, page in enumerate(reader.pages, start=1)
]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

model_path = Path(__file__).parent / "models" / "all-MiniLM-L6-v2"
model_name = (
    str(model_path)
    if model_path.is_dir()
    else "sentence-transformers/all-MiniLM-L6-v2"
)
embedding_model = HuggingFaceEmbeddings(model_name=model_name)

vectorstore = Chroma.from_documents(
    documents=chunks, 
    embedding=embedding_model,
    persist_directory="chroma-db"
    )


