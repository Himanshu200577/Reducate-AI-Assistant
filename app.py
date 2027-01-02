
import streamlit as st
import requests
import numpy as np
import io
import time
from pypdf import PdfReader

# Configuration
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen3:1.7b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1000
OVERLAP = 150
TOP_K = 4

st.set_page_config(
    page_title="Reducate AI Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Reducate AI Assistant")
st.write("Ask questions about your PDF using local AI.")

def create_chunks(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            content = text[start:end].strip()

            if content:
                chunks.append({
                    "text": content,
                    "page": page_number
                })

            if end >= len(text):
                break

            start = end - OVERLAP

    return chunks, len(reader.pages)


def get_embeddings(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=300
    )

    response.raise_for_status()
    return np.array(response.json()["embeddings"])


@st.cache_data(show_spinner=False)
def build_index(pdf_bytes):
    chunks, page_count = create_chunks(pdf_bytes)

    if not chunks:
        raise ValueError("No readable text found in this PDF.")

    texts = [
        "search_document: " + chunk["text"]
        for chunk in chunks
    ]

    embeddings = get_embeddings(texts)

    return chunks, embeddings, page_count


def retrieve_chunks(question, chunks, embeddings):
    query_embedding = get_embeddings([
        "search_query: " + question
    ])[0]

    # Cosine similarity
    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(
        embeddings, axis=1
    )

    scores = np.dot(embeddings, query_embedding) / (
        document_norms * query_norm + 1e-10
    )

    best_indices = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for index in best_indices:
        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results


def generate_answer(question, results):
    context = ""

    for item in results:
        context += (
            f"\n[Page {item['page']}]\n"
            f"{item['text']}\n"
        )

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the supplied PDF passages.

Rules:
1. Do not invent information.
2. If the answer is unavailable, clearly say:
   "The answer was not found in the provided document."
3. Cite the page number for every factual answer.
4. Keep the answer clear and simple.

PDF PASSAGES:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "think": False,
            "stream": False,
            "options": {
                "num_predict": 250,
                "temperature": 0.2
            }
        },
        timeout=(15, 600)
    )

    response.raise_for_status()
    return response.json()["response"]


uploaded_file = st.file_uploader(
    "Upload your PDF (40+ pages)",
    type=["pdf"]
)

if uploaded_file is not None:

    try:
        pdf_bytes = uploaded_file.getvalue()

        with st.spinner("Reading PDF and creating search index..."):
            chunks, embeddings, page_count = build_index(
                pdf_bytes
            )

        st.success("PDF indexed successfully!")

        col1, col2 = st.columns(2)

        col1.metric("Total PDF pages", page_count)
        col2.metric("Searchable text chunks", len(chunks))

        if page_count < 40:
            st.warning(
                "The assignment requires a public document "
                "with at least 40 pages."
            )

        st.divider()

        question = st.text_input(
            "Ask a question about your PDF"
        )

        if st.button("Get Answer", type="primary"):

            if question.strip():

                try:
                    start_time = time.perf_counter()

                    with st.spinner(
                        "Searching document and generating answer..."
                    ):
                        results = retrieve_chunks(
                            question,
                            chunks,
                            embeddings
                        )

                        answer = generate_answer(
                            question,
                            results
                        )

                    elapsed = time.perf_counter() - start_time

                    st.subheader("AI Answer")
                    st.write(answer)

                    st.caption(
                        f"Response time: {elapsed:.2f} seconds"
                    )

                    st.subheader("Retrieved PDF Sources")

                    for item in results:
                        with st.expander(
                            f"Page {item['page']} | "
                            f"Similarity: {item['score']:.3f}"
                        ):
                            st.write(item["text"])

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Cannot connect to Ollama. "
                        "Check whether Ollama is running."
                    )

                except requests.exceptions.Timeout:
                    st.error(
                        "AI response timed out. Please try again."
                    )

                except Exception as e:
                    st.error(f"Error: {e}")

            else:
                st.warning("Please enter a question.")

    except Exception as e:
        st.error(f"PDF processing error: {e}")
