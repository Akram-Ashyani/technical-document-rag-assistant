import streamlit as st
from src.embeddings import load_embedding_model, load_embeddings
from src.reranker import load_reranker, rerank_chunks
from src.retriever import retrieve_top_chunks
from src.answer_generator import generate_answer

EMBEDDING_STORE_DIR = "data/embedding_store" # where to store chunks and embeddings

# Cache models so they are not loaded after every interaction
@st.cache_resource
def load_models():
    embedding_model = load_embedding_model()
    reranker = load_reranker()
    return embedding_model, reranker

# Cache previously saved document embeddings
@st.cache_data
def load_document_data():
    return load_embeddings(EMBEDDING_STORE_DIR)

st.set_page_config(page_title="Technical Document AI Assistant",
                   page_icon="📄", layout="wide")

st.title("Technical Document AI Assistant")
st.write("Ask questions about technical PDF documents using RAG,")

# Sidebar settings
with st.sidebar:
    st.header("Settings")

    answer_mode = st.selectbox("Answer generation", ["ollama", "basic"])

    top_k = st.slider("Number of retrieved chunks", min_value=1, max_value=5, value=3)

    st.write("Document: Raspberry Pi Pico W Datasheet")

# Load models and saved embeddings
with st.spinner("Loading models and embeddings..."):
    embedding_model, reranker = load_models()
    chunks, chunk_embeddings = load_document_data()

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

#Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if "sources" in message:
            with st.expander("Retrieved chunks"):
                for result in message["sources"]:
                    st.write(
                        f"Page {result['page_number']} | "
                        f"Chunk {result['chunk_id']} | "
                        f"Cosine: {result['score']:.3f} | "
                        f"Rerank: {result['rerank_score']:.3f}"
                    )

# User question
question = st.chat_input("Ask a question about the document")

if question:
    st.session_state.messages.append({"role": "user", "content":question})

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):

            initial_results = retrieve_top_chunks(question, chunks, chunk_embeddings,
                                                  embedding_model, top_k=10)
            
            if initial_results:
                results = rerank_chunks(question, initial_results, reranker, top_k=top_k)

                answer = generate_answer(question, results, mode=answer_mode)

            else:
                results = []
                answer = "No chunk retrieved."
            
        st.write(answer)

        with st.expander("Retrieved chunks"):
            for result in results:
                st.write(
                    f"Page {result['page_number']} | "
                    f"Chunk {result['chunk_id']} | "
                    f"Cosine: {result['score']:.3f} | "
                    f"Rerank: {result['rerank_score']:.3f}"
                )

        st.session_state.messages.append({"role": "assistant", "content": answer,
                                          "sources": results})
