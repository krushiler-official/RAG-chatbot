from langchain_community.document_loaders import WebBaseLoader
from pathlib import Path

url = "https://www.apple.com/in/macbook-pro/"
loader = WebBaseLoader(url)
docs = loader.load()
print(docs)