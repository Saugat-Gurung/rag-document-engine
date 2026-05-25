import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Configuration ---
# We will create a folder to store the vector database locally
PERSIST_DIRECTORY = "./chroma_db"
# This is the open-source model we use to convert text into numbers
EMBEDDING_MODEL = "all-MiniLM-L6-v2" 

def process_and_store_pdf(pdf_path):
    """
    Reads a PDF, chunks the text, and saves it to a local vector database.
    """
    print(f"Loading document: {pdf_path}")
    
    # 1. Load the PDF
    # PyPDFLoader reads the raw text from your Master's paper
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    # 2. Split the Text
    # LLMs have a memory limit. We can't feed it the entire paper at once.
    # We chop the text into 1000-character chunks, with a 200-character overlap
    # so we don't accidentally cut a sentence in half.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Document split into {len(chunks)} chunks.")

    # 3. Create Embeddings
    # We use a free HuggingFace model to turn those chunks into vectors.
    print("Initializing embedding model (this may take a moment to download on first run)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Store in ChromaDB
    # We save these vectors into a local folder so we don't have to re-process the PDF every time.
    print("Creating and saving Vector Database...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    
    print(f"Success! Vector database saved to {PERSIST_DIRECTORY}")
    return vector_db

# --- Test the Script ---
# This block only runs if you execute this specific file directly
if __name__ == "__main__":
    # IMPORTANT: You need to put your actual Master's PDF in the same folder as this script
    # and rename it to 'masters_paper.pdf', or change the name below to match your file.
    pdf_filename = "masters_paper.pdf" 
    
    if os.path.exists(pdf_filename):
        process_and_store_pdf(pdf_filename)
    else:
        print(f"Error: Could not find {pdf_filename} in the current directory.")