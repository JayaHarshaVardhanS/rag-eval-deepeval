import os
import re
import glob
import time

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()  # loads OPENAI_API_KEY from .env

DATA_DIR = "data"
DB_DIR = "chroma_store"


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        for line in open(path, encoding="utf-8") if hasattr(open, 'encoding') else open(path): # Safe text encoding
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store():
    # embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    # embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    if os.path.exists(DB_DIR):
        print(f"Loading existing Chroma DB: {DB_DIR}")
        store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
        )
        print("Chroma document count:", store._collection.count())
        return store

    print("Creating new Chroma DB...")

    docs = load_transcripts()

    print("Loaded documents:", len(docs))

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    print("Created chunks:", len(chunks))

    # --- UPDATED SAFE BATCH INGESTION LOGIC ---
    BATCH_SIZE = 50   
    DELAY_SECONDS = 35 
    
    # 1. Initialize the Chroma store using the VERY FIRST batch of chunks
    first_batch = chunks[0 : BATCH_SIZE]
    print(f"Initializing collection and uploading Batch 1...")
    
    store = Chroma.from_documents(
        documents=first_batch,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    
    # 2. Loop through and ingest the remaining chunks safely
    if len(chunks) > BATCH_SIZE:
        print(f"Pausing for {DELAY_SECONDS} seconds to avoid initial rate spikes...")
        time.sleep(DELAY_SECONDS)
        
        for i in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
            
            print(f"Uploading batch {batch_num}/{total_batches}...")
            store.add_documents(documents=batch)
            
            # Pause on all remaining iterations except the final batch
            if i + BATCH_SIZE < len(chunks):
                print(f"Approaching rate limit window. Pausing for {DELAY_SECONDS} seconds...")
                time.sleep(DELAY_SECONDS)
                
    print("All chunks successfully embedded and saved to Chroma!")
    return store
    # --- END OF UPDATED LOGIC ---

def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 3})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is regression testing?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")