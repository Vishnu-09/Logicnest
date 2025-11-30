import streamlit as st
import zipfile
import os
import tempfile
from PyPDF2 import PdfReader
import pytesseract
from PIL import Image
import docx2txt
import pandas as pd
from io import BytesIO
import speech_recognition as sr
import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from fpdf import FPDF
import datetime

# Load API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing. Check your .env file.")

# API Endpoint for Gemini-2.0-Flash
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"

# Extraction Functions
def extract_text_from_pdf(pdf):
    text = ""
    reader = PdfReader(pdf)
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_image(file):
    pytesseract.pytesseract.tesseract_cmd = 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'
    return pytesseract.image_to_string(Image.open(file))

def extract_text_from_docx(file):
    return docx2txt.process(file)

def extract_text_from_csv(file):
    return pd.read_csv(file).to_csv(index=False, sep="\t")

def extract_text_from_audio(file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(file) as source:
        audio = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio)
        except:
            return "[Unclear audio content]"

def extract_and_process_zip(zip_file):
    text = ""
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(zip_file, "r") as zip_ref:
            zip_ref.extractall(temp_dir)
        for root, _, files in os.walk(temp_dir):
            for file in files:
                ext = file.split(".")[-1].lower()
                path = os.path.join(root, file)
                with open(path, "rb") as f:
                    content = BytesIO(f.read())
                    content.name = file
                    if ext == "pdf": text += extract_text_from_pdf(content)
                    elif ext in ["jpg", "jpeg", "png"]: text += extract_text_from_image(content)
                    elif ext == "docx": text += extract_text_from_docx(content)
                    elif ext == "csv": text += extract_text_from_csv(content)
                    elif ext in ["wav", "mp3", "m4a"]: text += extract_text_from_audio(content)
    return text

def scrape_website(url):
    r = requests.get(url)
    return BeautifulSoup(r.text, 'html.parser').get_text(separator="\n") if r.status_code == 200 else "Failed to scrape website."

def get_text_chunks(text):
    return RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000).split_text(text)

def create_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def call_gemini_api(prompt):
    headers = {
        "Content-Type": "application/json"
    }
    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }]
    }
    response = requests.post(API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        result = response.json()
        return result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "No response from API.")
    else:
        return f"API request failed: {response.status_code} - {response.text}"

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. If the answer is not in the context, reply naturally from your general knowledge.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    def chain(input_docs, question):
        context = "\n".join([doc.page_content for doc in input_docs])
        formatted_prompt = prompt_template.format(context=context, question=question)
        return call_gemini_api(formatted_prompt)
    return chain

def handle_question(question, context_mode):
    if context_mode:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            docs = vector_db.similarity_search(question)
            chain = get_conversational_chain()
            return chain(docs, question)
        except:
            return "No uploaded data available. Answering using AI's general knowledge.\n\n" + fallback_general_ai(question)
    else:
        return fallback_general_ai(question)

def fallback_general_ai(prompt):
    return call_gemini_api(prompt)

def save_chat_as_pdf(chat_history):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    for chat in chat_history:
        pdf.multi_cell(0, 10, f"You: {chat['user']}\nAgent: {chat['bot']}\n", border=0)
        pdf.ln()
    filename = f"LogicNest_Chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# --- Streamlit App ---
st.set_page_config("LogicNest V1", layout="wide")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "input_value" not in st.session_state:
    st.session_state.input_value = ""

# Simplified CSS for a clean UI, with updated toggle styling
st.markdown("""
    <style>
        /* Chat bubble styling */
        .user-message {
            text-align: right;
            margin: 5px 0;
        }
        .user-message div {
            display: inline-block;
            background-color: #007bff;
            color: white;
            padding: 8px 12px;
            border-radius: 10px;
            max-width: 70%;
        }
        .bot-message {
            text-align: left;
            margin: 5px 0;
        }
        .bot-message div {
            display: inline-block;
            background-color: #e6e6e6;
            color: black;
            padding: 8px 12px;
            border-radius: 10px;
            max-width: 70%;
        }
        /* Input styling */
        .stTextInput > div > input {
    border: 1px solid #ccc;
    border-radius: 10px;
    padding: 5px;
    width: 300px;         /* Adjust as needed */
    font-size: 14px;      /* Smaller font for compact look */
}

        .stTextInput > div > input {
            border: 1px solid #ccc;
            border-radius: 10px;
            padding: 5px;
        }
        .stButton > button {
            border-radius: 10px;
            background-color: #007bff;
            color: white;
        }
        .stButton > button:hover {
            background-color: #0056b3;
        }
        /* Context Mode toggle styling */
        .context-mode-container {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 5px;
            font-size: 12px;
            margin-top: 5px;
        }
        .context-mode-label {
            white-space: nowrap;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar for uploads and scraping
with st.sidebar:
    st.title("📂 Upload & Scrape")
    files = st.file_uploader("Upload Files", accept_multiple_files=True)
    scrape_url = st.text_input("Website URL")
    if st.button("Process Inputs"):
        raw = ""
        for file in files:
            if file.type == "application/zip":
                raw += extract_and_process_zip(file)
            elif file.type == "application/pdf":
                raw += extract_text_from_pdf(file)
            elif file.type.startswith("image"):
                raw += extract_text_from_image(file)
            elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                raw += extract_text_from_docx(file)
            elif file.type == "text/csv":
                raw += extract_text_from_csv(file)
            elif file.type.startswith("audio"):
                raw += extract_text_from_audio(file)
        if scrape_url:
            raw += scrape_website(scrape_url)
        chunks = get_text_chunks(raw)
        create_vector_store(chunks)
        st.success("Files/Web content processed successfully!")

# Header
st.markdown("<h1 style='text-align: center;'> LogicNest-V1</h1>", unsafe_allow_html=True)

# Context Mode Toggle (positioned in top-right, on one line)
col_left, col_right = st.columns([5, 1])
with col_right:
    with st.container():
        st.markdown("<div class='context-mode-container'>", unsafe_allow_html=True)
        st.session_state.context_mode = st.checkbox(
            "Context Mode",
            value=st.session_state.get('context_mode', True),
            key="context_mode_toggle",
            help="Use uploaded/web data"
        )
        st.markdown("</div>", unsafe_allow_html=True)

# Chat history
with st.container():
    for chat in st.session_state.chat_history:
        st.markdown(f"""
            <div class='user-message'>
                <div>{chat['user']}</div>
            </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
            <div class='bot-message'>
                <div>{chat['bot']}</div>
            </div>
        """, unsafe_allow_html=True)

# Centered input area
with st.container():
    st.markdown("<div class='input-container'>", unsafe_allow_html=True)
    question = st.text_input("Ask me anything:", value=st.session_state.input_value, key="question_input", placeholder="Ask me anything", label_visibility="collapsed")
    col_btn1, col_btn2 = st.columns([3, 1])
    with col_btn1:
        if st.button("Submit"):
            if question:
                answer = handle_question(question, st.session_state.context_mode)
                st.session_state.chat_history.append({"user": question, "bot": answer})
                st.session_state.input_value = ""
                st.rerun()
    with col_btn2:
        if st.button("Download PDF"):
            file_path = save_chat_as_pdf(st.session_state.chat_history)
            with open(file_path, "rb") as f:
                st.download_button("Download PDF", f, file_name=file_path, key="download_pdf")
    st.markdown("</div>", unsafe_allow_html=True)