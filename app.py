import streamlit as st
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
    )

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

st.title("📄 PDF RAG Chatbot")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:

    # Read PDF
    reader = PdfReader(uploaded_file)

    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    st.success(f"Created {len(chunks)} chunks!")

    # Create embeddings
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vector = model.encode(chunks[0])

    st.write("Embedding Size:", len(vector))

    # Create FAISS DB
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_texts(
        chunks,
        embedding_model
    )

    st.success("FAISS Vector Database Created!")

if st.button("Summarize PDF"):
    model = genai.GenerativeModel("gemini-2.5-flash")

    summary = model.generate_content(
        f"Give a short summary of this PDF:\n{text[:5000]}"
    )

    st.subheader("PDF Summary")
    st.write(summary.text)

# Question box should be OUTSIDE the button block
question = st.text_input("Ask a question")

if question:

    docs = db.similarity_search(question, k=3)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer only using the context below.

If the answer is not found in the context, say:
'I could not find the answer in the uploaded PDF.'

Context:
{context}

Question:
{question}
"""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")

        response = model.generate_content(prompt)

        st.subheader("Answer")
        st.write(response.text)

    except Exception as e:
        st.error(f"Gemini Error: {e}")

        st.subheader("Retrieved Context")
        for doc in docs:
            st.write(doc.page_content)