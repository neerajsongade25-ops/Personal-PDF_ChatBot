from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  # Automatically loads GROQ_API_KEY


def load_and_split_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(pages)


# def create_vector_store(chunks):
#     # Free local embeddings (~90 MB download on first run, then cached)
#     embeddings = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )
#     return Chroma.from_documents(documents=chunks, embedding=embeddings)

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

@st.cache_resource
def get_embeddings():
    # Loads into server RAM once and is shared across all users/uploads
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

def create_vector_store(chunks):
    embeddings = get_embeddings()
    return FAISS.from_documents(documents=chunks, embedding=embeddings)


def format_chat_history(chat_history: list, max_messages: int = 6):
    lc_messages = []
    for msg in chat_history[-max_messages:]:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))
    return lc_messages


def ask_question(vector_store, question: str, chat_history: list):
    # Use "openai/gpt-oss-20b" for max speed, or "openai/gpt-oss-120b" for deeper reasoning
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    lc_history = format_chat_history(chat_history)

    if lc_history:
        contextualize_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Given a chat history and the latest user question which might "
                "reference context in the chat history, formulate a standalone "
                "question that can be understood without the chat history. "
                "Do NOT answer the question—just rewrite it if needed, "
                "otherwise return it as is.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])
        contextualized_query = (
            contextualize_prompt | llm | StrOutputParser()
        ).invoke({"chat_history": lc_history, "question": question})
    else:
        contextualized_query = question

    # Fallback guard so an empty string is never sent to Chroma
    contextualized_query = (contextualized_query or "").strip() or question

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(contextualized_query)
    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful document assistant. Answer the question using "
            "ONLY the context below. If the answer is not in the context, say: "
            "\"I couldn't find that in the uploaded PDF.\"\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    answer = (qa_prompt | llm | StrOutputParser()).invoke({
        "context": context,
        "chat_history": lc_history,
        "question": question,
    })

    return answer, relevant_docs, contextualized_query