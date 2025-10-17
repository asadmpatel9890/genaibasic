from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_FILE = "data/faqs.md"
DB_DIR = "chroma_db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

if __name__ == "__main__":
    loader = TextLoader(DATA_FILE)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", " "]
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    vectordb.persist()

    print(f"✅ Indexed {len(chunks)} chunks into {DB_DIR}")
