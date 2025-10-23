import os
import streamlit as st
import pickle
import time
import langchain
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.chains.qa_with_sources.loading import load_qa_with_sources_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env

st.title("News Research Tool")
st.sidebar.title("News Article URLs")

urls = []

for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

main_placeholder = st.empty()

process_url_clicked = st.sidebar.button("Process URLs")

llm = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    temperature=0.9,
    max_tokens=500
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if process_url_clicked:
    loader = UnstructuredURLLoader(urls=urls)  
    main_placeholder.text("Data Loading Started...")
    data = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )

    main_placeholder.text("Text Splitter Started...")
    docs = text_splitter.split_documents(data)

    main_placeholder.text("Embedding Vector Started Building...")
    time.sleep(2)

    vectorindex = FAISS.from_documents(docs, embeddings)
    vectorindex.save_local("faiss_index1")

INDEX_DIR = "C:/equity_research_tool/faiss_index1"

vectorindex = None
if os.path.exists(INDEX_DIR):
    vectorindex = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

query = main_placeholder.text_input("Question: ")
if query and vectorindex:
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorindex.as_retriever(),
        return_source_documents=True  # This ensures sources are returned
    )

    result = chain({"query": query})

    # Extract answer and sources correctly
    answer = result["result"]
    sources = list(set([doc.metadata["source"] for doc in result["source_documents"]]))  

    st.header("Answer")
    st.write(answer)
    
    if sources:
        st.subheader("Sources")
        for source in sources:
            st.write(source)
