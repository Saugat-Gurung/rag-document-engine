import os
import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# --- Configuration ---
os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY_HERE"
PERSIST_DIRECTORY = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Page Setup & UI Configuration ---
st.set_page_config(page_title="Research AI Assistant", page_icon="🔬", layout="wide")

# Sidebar for Architecture Flex
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e4/Meta_Inc._logo.jpg/1200px-Meta_Inc._logo.jpg", width=50) # Optional aesthetic touch
    st.title("⚙️ Engine Specs")
    st.markdown("**Vector Database:** ChromaDB (Local)")
    st.markdown("**Embeddings:** Hugging Face MiniLM")
    st.markdown("**LLM Inference:** Groq Llama-3.1-8B")
    st.divider()
    st.markdown("### How it works:")
    st.markdown("1. Uploads PDF into chunks.\n2. Converts chunks to vectors.\n3. Retrieves relevant math/text.\n4. Feeds to Llama-3.1 via Groq.")

st.title("🔬 Document Intelligence Engine")
st.caption("A completely private, local RAG pipeline analyzing SMOTE vs. ADASYN research.")
st.divider()

# --- Load the Core Components ---
@st.cache_resource
def load_rag_components():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(temperature=0.1, model_name="llama-3.1-8b-instant")
    return retriever, llm

retriever, llm = load_rag_components()

# --- Session State (Memory for Chat UI) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Modern Chat Input ---
if user_query := st.chat_input("Ask a question about the research..."):
    # Add user message to UI
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing vectors..."):
            source_docs = retriever.invoke(user_query)
            context_text = "\n\n".join([doc.page_content for doc in source_docs])
            
            prompt = f"""Use the following pieces of retrieved context to answer the question. 
            If the answer is not in the context, say "I cannot find the answer in the provided document."
            Context: {context_text}
            Question: {user_query}
            Answer:"""
            
            response = llm.invoke(prompt)
            st.markdown(response.content)
            
            # Show sources neatly in an expander
            with st.expander("📚 View Source Evidence"):
                for i, doc in enumerate(source_docs):
                    st.markdown(f"**Reference {i+1}:**")
                    st.text(doc.page_content)
                    
    # Save AI response to memory
    st.session_state.messages.append({"role": "assistant", "content": response.content})