import streamlit as st
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pytesseract
from PIL import Image
import pdfplumber
import requests
import xml.etree.ElementTree as ET
import re
import time
import traceback

LLM_MODEL = "llama2"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def extract_text_from_pdf(file):
    """Extracts text from an uploaded PDF file."""
    try:
        with pdfplumber.open(file) as pdf:
            return "".join(page.extract_text() for page in pdf.pages if page.extract_text())
    except Exception as e:
        st.error(f"Error reading PDF file: {e}")
        return ""

def extract_text_from_image(image_file):
    """Extracts text from an uploaded image file using Tesseract OCR."""
    try:
        image = Image.open(image_file)
        return pytesseract.image_to_string(image)
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return ""

def fetch_from_health_api(query):
    """Fetches a health topic summary from a public health API."""
    base_url = "https://wsearch.nlm.nih.gov/ws/query"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    params = {"db": "healthTopics", "term": query, "rettype": "snippet"}
    try:
        response = requests.get(base_url, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        content_node = root.find(".//content[@name='FullSummary']")
        if content_node is not None and content_node.text:
            return re.sub('<[^<]+?>', '', content_node.text.strip())
    except requests.exceptions.RequestException as e:
        print(f"Health API request failed: {e}")
        st.toast("Could not connect to the Health API.", icon="🌐")
    except ET.ParseError as e:
        print(f"Health API response parsing failed: {e}")
        st.toast("Could not parse API response.", icon="XML")
    return None

def simplify_query_for_api(query):
    """Strips common conversational prefixes from a query to improve API search results."""
    query = query.lower().strip()
    prefixes = ["what is", "what are", "tell me about", "can you explain", "explain", "information on"]
    for prefix in prefixes:
        if query.startswith(prefix):
            return query[len(prefix):].strip().replace("?", "")
    return query.replace("?", "")

def create_report_rag_chain(report_text):
    """Creates a RAG (Retrieval-Augmented Generation) chain for querying a specific report."""
    if not report_text or not report_text.strip():
        st.error("The extracted text is empty. Cannot build analysis engine.")
        return None
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_text(report_text)
    if not chunks:
        st.error("Failed to split the document into manageable chunks.")
        return None
    try:
        embedding_function = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
        vectorstore = Chroma.from_texts(texts=chunks, embedding=embedding_function)
    except Exception as e:
        st.error(f"Failed to create vector store: {e}")
        return None
    llm = Ollama(model=LLM_MODEL)
    prompt_template = """
    You are a professional medical assistant specialized in interpreting lab reports for patients.
    Your goal is to explain complex medical terms and results in a clear and simple way.
    Do not provide a diagnosis or medical advice. Always advise the user to consult with their doctor.
    Use the provided context from the user's report to answer their questions accurately.

    Context:
    {context}
    Question: {input}
    Answer:
    """
    prompt = PromptTemplate.from_template(prompt_template)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectorstore.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    return retrieval_chain

st.set_page_config(page_title="MediBot Assistant", layout="wide", initial_sidebar_state="expanded")

if "rag_chain" not in st.session_state: st.session_state.rag_chain = None
if "report_text" not in st.session_state: st.session_state.report_text = ""
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "general_qa_history" not in st.session_state: st.session_state.general_qa_history = []

def reset_analysis():
    """Resets the session state to start a new report analysis."""
    st.session_state.rag_chain = None
    st.session_state.report_text = ""
    st.session_state.chat_history = []
    st.toast("New analysis started.", icon="✨")
    time.sleep(1); st.rerun()

with st.sidebar:
    st.title("🩺 MediBot Assistant")
    st.markdown("Your personal AI-powered health report analyzer.")

    if st.session_state.rag_chain:
        st.button("Start New Report Analysis", on_click=reset_analysis, use_container_width=True, type="primary")
        st.markdown("### Analyzed Report Text")
        st.text_area("Extracted Text", st.session_state.report_text, height=300, disabled=True)
    else:
        st.info("Upload a report on the main page to begin the analysis.")
    
    st.markdown("---")

st.title("🩺 MediBot Assistant")
st.title("Get Insights About Your Health")
st.markdown("This tool helps you understand your medical reports and provides general health information. Start by uploading your report below.")


with st.container(border=True):
    st.header("🔬 Analyze Your Medical Report")

    if not st.session_state.rag_chain:
        st.markdown("Upload your medical report (PDF or Image) or paste the text directly.")
        input_method = st.radio("Choose your input method:", ("Upload PDF", "Upload Image", "Paste Text"), horizontal=True, key="input_method")
        
        report_text_input = ""
        uploaded_file = None
        
        if input_method == "Upload PDF":
            uploaded_file = st.file_uploader("Select a PDF file", type="pdf", label_visibility="collapsed")
        elif input_method == "Upload Image":
            uploaded_file = st.file_uploader("Select an image file", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        elif input_method == "Paste Text":
            report_text_input = st.text_area("Paste your report text here:", height=250, label_visibility="collapsed")
        
        if st.button("Analyze Report", type="primary"):
            with st.spinner("Processing your report... Please wait."):
                if uploaded_file:
                    if input_method == "Upload PDF": report_text_input = extract_text_from_pdf(uploaded_file)
                    elif input_method == "Upload Image": report_text_input = extract_text_from_image(uploaded_file)
                
                if report_text_input:
                    st.session_state.report_text = report_text_input
                    st.session_state.rag_chain = create_report_rag_chain(report_text_input)
                    if st.session_state.rag_chain:
                        st.success("Analysis complete!"); time.sleep(2); st.rerun()
                else:
                    st.error("No text could be extracted. Please try again.")
    else:
        st.markdown("Your report is ready. Ask questions below.")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        if prompt := st.chat_input("Ask a question about your report...", key="report_chat"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.rag_chain.invoke({"input": prompt})
                    answer = response.get('answer', "I couldn't find an answer in the report.")
                    st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
st.markdown("---")

with st.container(border=True):
    st.header("🌐 Ask a General Health Question")
    st.markdown("Get information on general health topics.")

    for entry in st.session_state.general_qa_history:
        with st.chat_message(entry["role"]):
            st.write(entry["content"])
            if entry["role"] == "assistant" and "source" in entry:
                with st.expander("Source: Trusted Health Topic"):
                    st.info(entry["source"])

    if general_query := st.chat_input("Ask a general health question...", key="general_chat"):
        st.session_state.general_qa_history.append({"role": "user", "content": general_query})
        with st.chat_message("user"):
            st.write(general_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating an answer..."):
                api_content = None
                simplified_query = simplify_query_for_api(general_query)
                api_content = fetch_from_health_api(simplified_query)

                if api_content:
                    st.toast(f"Found a trusted article for '{simplified_query}'.", icon="✅")
                    prompt_context = f"Based ONLY on this trusted information: {api_content}. Please answer the user's question: '{general_query}'"
                else:
                    prompt_context = f"You are an informational AI assistant. The question is: {general_query}"

                try:
                    general_llm = Ollama(model=LLM_MODEL)
                    answer = general_llm.invoke(prompt_context)
                    st.write(answer)

                    if api_content:
                        with st.expander("Source: Trusted Health Topic"):
                            st.info(api_content)

                    assistant_response = {"role": "assistant", "content": answer}
                    if api_content:
                        assistant_response["source"] = api_content
                    st.session_state.general_qa_history.append(assistant_response)

                except Exception as e:
                    error_message = "FATAL: Cannot connect to local AI model (Ollama). Please ensure it is running."
                    st.error(error_message)
                    print(f"--- OLLAMA CONNECTION ERROR ---\n{traceback.format_exc()}\n-----------------------------")
                    st.session_state.general_qa_history.append({"role": "assistant", "content": error_message})