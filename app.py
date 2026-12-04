import hashlib
import os
from io import BytesIO

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from pypdf.errors import PdfReadError


EMBEDDING_MODEL = "gemini-embedding-001"
ANSWER_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
SYSTEM_INSTRUCTION = (
    "Answer ONLY from the retrieved policy chunks. Combine applicable rules across "
    "multiple sections when needed. If the answer is absent from the chunks, say "
    '"I cannot find that in the policy document". Do not guess or use outside knowledge.'
)


def extract_policy_chunks(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(BytesIO(pdf_bytes))
    if reader.is_encrypted:
        raise ValueError("This PDF is encrypted. Upload an unencrypted policy PDF.")

    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue

        page_label = f"[Page {page_number}]\n"
        content_size = CHUNK_SIZE - len(page_label)
        stride = content_size - CHUNK_OVERLAP
        for start in range(0, len(page_text), stride):
            text = page_text[start : start + content_size]
            if text.strip():
                chunks.append(page_label + text)

    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDF.")
    return chunks


def create_embeddings(
    client: genai.Client, texts: list[str], task_type: str
) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    if not response.embeddings or len(response.embeddings) != len(texts):
        raise ValueError("The embedding service returned an unexpected number of vectors.")

    vectors = np.asarray(
        [embedding.values for embedding in response.embeddings], dtype=np.float32
    )
    if vectors.ndim != 2 or not np.all(np.isfinite(vectors)):
        raise ValueError("The embedding service returned invalid vector values.")
    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("The embedding service returned a zero-length vector.")
    return vectors


def retrieve_top_chunks(
    question_vector: np.ndarray, chunks: list[str], chunk_vectors: np.ndarray
) -> list[str]:
    question_norm = np.linalg.norm(question_vector)
    if question_norm == 0:
        raise ValueError("The question embedding has zero length.")

    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    similarities = (chunk_vectors @ question_vector) / (chunk_norms * question_norm)
    top_indices = np.argsort(similarities)[::-1][: min(TOP_K, len(chunks))]
    return [chunks[index] for index in top_indices]


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="HR Policy Chatbot", page_icon="📄")
    st.title("Company HR Policy Chatbot")
    st.write("Upload an HR policy PDF and ask questions about its contents.")

    uploaded_file = st.file_uploader("Upload your HR policy PDF", type=["pdf"])
    if uploaded_file is None:
        return

    pdf_bytes = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(pdf_bytes).hexdigest()
    if st.session_state.get("policy_fingerprint") != fingerprint:
        st.session_state["policy_fingerprint"] = fingerprint
        st.session_state.pop("policy_chunks", None)
        st.session_state.pop("policy_vectors", None)
        st.session_state["messages"] = []

    if st.button("Process PDF", type="primary"):
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "PASTE_MY_KEY_HERE":
            st.error("Add your Google Gemini API key to the GEMINI_API_KEY setting in .env.")
        else:
            try:
                chunks = extract_policy_chunks(pdf_bytes)
            except (PdfReadError, ValueError) as error:
                st.error(f"Could not read the policy PDF: {error}")
            else:
                with st.spinner("Creating policy embeddings..."):
                    client = genai.Client(api_key=api_key)
                    vectors = create_embeddings(client, chunks, "RETRIEVAL_DOCUMENT")
                st.session_state["policy_chunks"] = chunks
                st.session_state["policy_vectors"] = vectors

    chunks = st.session_state.get("policy_chunks")
    vectors = st.session_state.get("policy_vectors")
    if chunks is None or vectors is None:
        st.info("Select **Process PDF** before asking a question.")
        return

    st.success(f"Policy ready: {len(chunks)} searchable chunks.")
    with st.form("question_form"):
        question = st.text_input("Your HR policy question")
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question.strip():
            st.warning("Enter a question about the policy.")
        else:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key or api_key == "PASTE_MY_KEY_HERE":
                st.error("Add your Google Gemini API key to the GEMINI_API_KEY setting in .env.")
            else:
                client = genai.Client(api_key=api_key)
                question_vector = create_embeddings(
                    client, [question.strip()], "RETRIEVAL_QUERY"
                )[0]
                retrieved_chunks = retrieve_top_chunks(
                    question_vector, chunks, vectors
                )
                prompt = (
                    "Retrieved policy chunks:\n\n"
                    + "\n\n---\n\n".join(retrieved_chunks)
                    + "\n\nEmployee question:\n"
                    + question.strip()
                )
                with st.spinner("Checking the policy..."):
                    response = client.models.generate_content(
                        model=ANSWER_MODEL,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            system_instruction=SYSTEM_INSTRUCTION,
                        ),
                    )
                if not response.text:
                    st.error("The answer service returned no text. Please try again.")
                else:
                    st.session_state["messages"].append(
                        {
                            "question": question.strip(),
                            "answer": response.text,
                            "chunks": retrieved_chunks,
                        }
                    )

    for message in st.session_state.get("messages", []):
        with st.chat_message("user"):
            st.markdown(message["question"])
        with st.chat_message("assistant"):
            st.markdown(message["answer"])
            with st.expander("View Retrieved Policy Chunks"):
                for index, chunk in enumerate(message["chunks"], start=1):
                    st.markdown(f"**Chunk {index}**")
                    st.code(chunk, language="text")


if __name__ == "__main__":
    main()
