import streamlit as st
from rag import (
    load_and_chunk_pdf,
    build_vector_store,
    build_qa_chain,
    is_summary_query,
    summarize_paper,
)
import tempfile
import os

st.set_page_config(page_title="Research Paper Q&A", page_icon="📄")
st.title("📄 Research Paper Q&A")
st.write("Upload a research paper and ask questions about it.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set.")
    st.info("Add OPENAI_API_KEY to your .env file, then restart the app.")
    st.stop()

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:
    # Re-index only when a new file is uploaded
    if "last_uploaded" not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
        pdf_bytes = uploaded_file.read()
        if not pdf_bytes:
            st.error("The uploaded PDF is empty. Please upload a valid PDF file.")
            st.stop()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_bytes)
            tmp_path = tmp_file.name

        try:
            with st.spinner("Reading and indexing your paper..."):
                chunks = load_and_chunk_pdf(tmp_path)
                vector_store = build_vector_store(chunks)
                qa_chain = build_qa_chain(vector_store)
        except Exception:
            st.error("Could not read or index this PDF. Please try another file.")
            st.stop()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        # Store in session state
        st.session_state.chunks = chunks
        st.session_state.qa_chain = qa_chain
        st.session_state.chat_history = []
        st.session_state.last_uploaded = uploaded_file.name

        st.success(f"Ready! Indexed {len(chunks)} chunks.")

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input
    query = st.chat_input("Ask a question about the paper...")

    if query:
        # Show user message
        with st.chat_message("user"):
            st.write(query)
        st.session_state.chat_history.append({"role": "user", "content": query})

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if is_summary_query(query):
                    result = summarize_paper(st.session_state.chunks)
                    answer = result["result"]
                    source_docs = result["source_documents"]
                else:
                    result = st.session_state.qa_chain.invoke({"question": query})
                    answer = result["answer"]
                    source_docs = result["source_documents"]

            st.write(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

            with st.expander("View source chunks"):
                for i, doc in enumerate(source_docs):
                    st.markdown(f"**Source {i+1} (page {doc.metadata['page'] + 1})**")
                    st.write(doc.page_content)
                    st.divider()