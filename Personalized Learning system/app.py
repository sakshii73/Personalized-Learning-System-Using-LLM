
import os
import streamlit as st
from dotenv import load_dotenv
from processor import extract_text
from embedder import create_faiss_index, load_faiss_index, get_similar_chunks
from llm_handler import generate_response, is_educational_with_llm

# Load API key
load_dotenv()

UPLOAD_FOLDER = "data/uploaded_docs"
FAISS_INDEX_PATH = "data/faiss_index"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

st.title("🎓 Personalized Learning System - Educational Assistant")

# 1. Choose interaction type
interaction_type = st.selectbox(
    "How would you like to interact?",
    ["Select", "Ask directly", "I have material to upload"]
)

vector_db = None
embedding_model = None

# 2. Upload and process material (only if user selects)
if interaction_type == "I have material to upload":
    uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt", "docx"])
    if uploaded_file:
        file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("✅ File uploaded successfully!")

        extracted_text = extract_text(file_path)
        if extracted_text.strip():
            num_chunks = create_faiss_index(extracted_text)
            st.info(f"🔍 {num_chunks} chunks created and stored in FAISS index.")
        else:
            st.error("❌ No readable text found in the uploaded document.")

    vector_db, embedding_model = load_faiss_index()
    if vector_db is None:
        st.warning("⚠️ FAISS index is missing. Please upload a document to continue.")

# 3. Help type selection
help_type = st.selectbox("What kind of help do you need?", ["Select", "Assignment", "Exam Questions", "Interview Questions", "Topic Explanations"])

# 4. Query box
query = st.text_area("✍️ Enter your educational question or topic")

# 5. Educational check (using LLM-based classification)
if st.button("Generate"):
    if help_type == "Select" or not query.strip() or interaction_type == "Select":
        st.warning("⚠️ Please select all required fields and enter a valid query.")
    elif not is_educational_with_llm(query):
        st.error("🚫 This assistant is only focused on **educational topics**. Please ask something related to learning or study.")
    else:
        # Ask directly
        if interaction_type == "Ask directly":
            # Empty FAISS usage — use just LLM
            response = generate_response(query, [], help_type)
        else:
            # Use FAISS
            retrieved_chunks = get_similar_chunks(query, vector_db, embedding_model)
            if retrieved_chunks:
                response = generate_response(query, retrieved_chunks, help_type)
            else:
                st.warning("⚠️ No relevant content found in the uploaded document.")
                response = None

        # Show response
        if response:
            st.subheader("📘 AI-Generated Content")
            st.markdown(response)

