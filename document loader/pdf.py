from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader(str(Path(__file__).with_name("GRU.pdf")))
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
    )

chunks = splitter.split_documents(docs)

print(chunks[0].page_content)
