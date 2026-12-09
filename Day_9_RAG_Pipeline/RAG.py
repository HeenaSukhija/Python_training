from dotenv import load_dotenv
from pathlib import Path
import os
load_dotenv()

## 1.) load pdf

from langchain_community.document_loaders import PyPDFLoader

BASE_DIR = Path(__file__).parent                   # folder where RAG.py is saved
loader = PyPDFLoader(str(BASE_DIR / "LLM_Connection_Guide.pdf"))
documents=loader.load()

## 2.) Split into chunks

from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitters= RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks=text_splitters.split_documents(documents)

## 3) create embedding
from langchain_huggingface import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
## 4 .) store embedding into chroma
from langchain_chroma import Chroma

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="source-aware-rag"
)

## 5.) similarity search

query="what is the report about?"
retrived_docs=vectorstore.similarity_search(query=query,k=3)

## build context + source
context_text=""
sources=[]

for i,doc in enumerate(retrived_docs):
    page=doc.metadata.get('page',"N/A")
    if isinstance(page, int):
        page = page + 1                     # PyPDFLoader starts at 0 → make it human (1, 2, 3...)
    source = doc.metadata.get("source", "PDF")

    context_text += f"\nChunk {i+1} (Page {page}):\n{doc.page_content}\n"

    sources.append({
        "chunk":i+1,
        "page":page,
        "source":source,
        "content":doc.page_content
    })

## 7- prompt llm with context 

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm=ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

prompt=PromptTemplate(
    template="""
     Answer the question only using the context below. Also provide the actual chunk during retrieval 
     along with the page number of documnet where i can find chunks
     Context:{context}
     Question:{question}
""",
input_variables=['context','question']
)

parser=StrOutputParser()

chain= prompt | llm | parser

answer=chain.invoke({
    "context":context_text,
    "question":query
})

print(answer)

for src in sources:
    print(f"chunk:{src['chunk']} | Page:{src['page']}")
    print(src['content'])
    print("---------------------------------------------")
