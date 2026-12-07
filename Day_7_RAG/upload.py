from fastapi import APIRouter,File,UploadFile,HTTPException
from openai import OpenAI
from dotenv import load_dotenv
import os
from pydantic import BaseModel
import chromadb
from pypdf import PdfReader
import uuid

load_dotenv()

router=APIRouter()

client=OpenAI(api_key=os.getenv(""))

chroma_client=chromadb.PersistentClient(
    path="./chroma_db"
)

collection=chroma_client.get_or_create_collection(
    name="document"
)

UPLOAD_DIR="upload"
os.makedirs(UPLOAD_DIR,exist_ok=True)

def extract(file_path:str):
    reader=PdfReader(file_path)
    text=""
    for page in reader.pages:
        page_text=page.extract_text()
        if page_text:
            text+=page_text + "\n"
    return text    
    
    
def chunk_text(text:str,chunk_size=1000,chunk_overlap=200):
    chunks=[]
    start=0
    while start<len(text):
        end=start+chunk_size
        chunk=text[start:end]
        chunks.append(chunk)
        start+=chunk_size-chunk_overlap
    return chunks

def text_embadding(text:str):
    response=client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )

    return response.data[0].embedding

@router.post("/upload")
def upload_pdf(file:UploadFile=File(...)):
    file_path=os.path.join(UPLOAD_DIR,file.filename)
    content= file.file.read()
    with open(file_path,"wb") as f:
        f.write(content)

    text=extract(file_path)
    chunks=chunk_text(text)

    for chunk in chunks:
        embedding=text_embadding(chunk)

        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[chunk],
            embeddings=[embedding],
             metadatas=[{"source": file.filename}]
        )

        return{
            "message":"File upload successfully",
            "filename":file.filename,
            "total_chunks":len(chunks)
        }

    


    