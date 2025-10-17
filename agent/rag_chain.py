from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


DB_DIR = "chroma_db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class RagService:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
        self.vectordb = Chroma(persist_directory=DB_DIR, embedding_function=self.embeddings)
        self.retriever = self.vectordb.as_retriever(search_kwargs={"k": 4})
        self.prompt = PromptTemplate.from_template("""
Context:
{context}

User Question:
{question}

Answer clearly and helpfully:
""")

    def make_chain(self, llm):
        def format_docs(docs):
            return "\n\n".join([d.page_content for d in docs])

        retrieval = RunnableParallel({
            "context": self.retriever | format_docs,
            "question": RunnablePassthrough(),
        })

        return retrieval | self.prompt | llm | StrOutputParser()
