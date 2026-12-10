# 4. Build the interactive web interface with Streamlit


import os
import tempfile
import streamlit as st
from rag_engine import load_and_split_pdf, create_vector_store, ask_question

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Question Answering Chatbot")
st.caption("Upload a PDF and ask questions powered by RAG + LangChain.")

# Initialize session memory so we don't re-embed the PDF on every message
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for PDF upload
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf" ,  key="pdf_uploader")

    if uploaded_file is not None and uploaded_file.name != st.session_state.current_file:
        with st.spinner("Reading PDF, splitting chunks, and creating embeddings..."):
            # PyPDFLoader requires a file path, so save to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                chunks = load_and_split_pdf(tmp_path)
                st.session_state.vector_store = create_vector_store(chunks)
                st.session_state.current_file = uploaded_file.name
                st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}!")
            finally:
                os.unlink(tmp_path)  # Clean up temp file

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box
# if question := st.chat_input("Ask a question about your PDF..."):
#     if st.session_state.vector_store is None:
#         st.warning("Please upload a PDF in the sidebar first.")
#     else:
#         st.session_state.messages.append({"role": "user", "content": question})
#         with st.chat_message("user"):
#             st.markdown(question)

#         with st.chat_message("assistant"):
#             with st.spinner("Searching document and generating answer..."):
#                 answer, sources = ask_question(st.session_state.vector_store, question)
#                 st.markdown(answer)

#                 # Show the retrieved chunks so you can SEE RAG working!
#                 with st.expander("View retrieved PDF chunks (Sources)"):
#                     for i, doc in enumerate(sources, 1):
#                         page_num = doc.metadata.get("page", 0) + 1
#                         st.markdown(f"**Chunk {i} — Page {page_num}**")
#                         st.write(doc.page_content)
#                         st.divider()

#         st.session_state.messages.append({"role": "assistant", "content": answer})






# Chat input box
if question := st.chat_input("Ask a question about your PDF..."):
    if st.session_state.vector_store is None:
        st.warning("Please upload a PDF in the sidebar first.")
    else:
        # Grab history BEFORE appending the new question so it isn't duplicated
        history_so_far = st.session_state.messages.copy()

        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Understanding context and searching document..."):
                answer, sources, rewritten_query = ask_question(
                    st.session_state.vector_store,
                    question,
                    history_so_far,
                )
                st.markdown(answer)

                # Inspect BOTH the rewritten query and the retrieved chunks
                with st.expander("View RAG details (Rewritten query & Sources)"):
                    st.markdown(f"**Search query sent to Chroma:** `{rewritten_query}`")
                    st.divider()
                    for i, doc in enumerate(sources, 1):
                        page_num = doc.metadata.get("page", 0) + 1
                        st.markdown(f"**Chunk {i} — Page {page_num}**")
                        st.write(doc.page_content)
                        st.divider()

        st.session_state.messages.append({"role": "assistant", "content": answer})