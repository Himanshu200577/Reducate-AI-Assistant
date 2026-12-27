
import streamlit as st
import requests
from pypdf import PdfReader

st.set_page_config(
    page_title="Reducate AI Assistant",
    page_icon="📚"
)

st.title("📚 Reducate AI Assistant")
st.write("Ask questions about your PDF using local AI.")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    try:
        reader = PdfReader(uploaded_file)
        pdf_text = ""

        for page in reader.pages:
            pdf_text += page.extract_text() or ""
            pdf_text += "\n"

        if not pdf_text.strip():
            st.error("No readable text found in this PDF.")
            st.stop()

        st.success("PDF uploaded successfully!")

        question = st.text_input(
            "Ask a question about your PDF"
        )

        if st.button("Get Answer"):

            if question.strip():

                prompt = f"""
Answer the question using the PDF content below.
If the answer is not present, say so.

PDF CONTENT:
{pdf_text[:8000]}

QUESTION:
{question}

ANSWER:
"""

                try:
                    with st.spinner("AI is thinking..."):

                        response = requests.post(
                            "http://localhost:11434/api/generate",
                            json={
                                "model": "qwen3:1.7b",
                                "prompt": prompt,
                                "think": False,
                                "stream": False,
                                "options": {
                                    "num_predict": 120,
                                    "temperature": 0.2
                                }
                            },
                            timeout=(15, 600)
                        )

                        response.raise_for_status()

                        answer = response.json()["response"]

                    st.subheader("AI Answer")
                    st.write(answer)

                except requests.exceptions.Timeout:
                    st.error("AI response timed out. Please try again.")

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to Ollama. Check whether it is running.")

                except requests.exceptions.HTTPError as e:
                    st.error(f"Ollama HTTP error: {e}")

                except Exception as e:
                    st.error(f"Error: {e}")

            else:
                st.warning("Please enter a question.")

    except Exception as e:
        st.error(f"PDF processing error: {e}")
