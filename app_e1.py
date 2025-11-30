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
import json
import hashlib
import uuid

# Load API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing. Check your .env file.")

# API Endpoint for Gemini-2.0-Flash
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"

# Initial questions for enterprise setup
INITIAL_QUESTIONS = [
    "What is your role or position within the organization?",
    "Which department or team are you primarily affiliated with?",
    "What specific challenge or task are you currently working on?",
    "What is your familiarity level with this subject area? (Beginner, Intermediate, Expert)",
    "What is your immediate goal for this interaction today?"
]

# Extraction Functions
def extract_text_from_pdf(pdf):
    text = ""
    reader = PdfReader(pdf)
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_image(file):
    # Set path based on OS or use system default
    if os.name == 'nt':  # Windows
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
    try:
        r = requests.get(url, timeout=10)
        return BeautifulSoup(r.text, 'html.parser').get_text(separator="\n") if r.status_code == 200 else "Failed to scrape website."
    except Exception as e:
        return f"Error scraping website: {str(e)}"

def get_text_chunks(text):
    return RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000).split_text(text)

def create_vector_store(chunks, store_name="faiss_index"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local(store_name)
    return vector_store

def call_gemini_api(prompt, context=None):
    headers = {
        "Content-Type": "application/json"
    }
    
    # Include user context if available
    if context:
        prompt = f"""
        USER CONTEXT:
        Role: {context.get('role', 'Unknown')}
        Department: {context.get('department', 'Unknown')}
        Current Task: {context.get('task', 'Unknown')}
        Expertise Level: {context.get('expertise', 'Unknown')}
        Goal: {context.get('goal', 'Unknown')}
        
        QUERY:
        {prompt}
        """
    
    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }]
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "No response from API.")
        else:
            return f"API request failed: {response.status_code} - {response.text}"
    except Exception as e:
        return f"Error calling API: {str(e)}"

def get_conversational_chain():
    prompt_template = """
    You are LogicNest E1, an enterprise assistant designed to provide detailed, accurate, and context-aware responses.
    
    USER CONTEXT:
    Role: {user_role}
    Department: {user_department}
    Current Task: {user_task}
    Expertise Level: {user_expertise}
    Goal: {user_goal}
    
    DOCUMENT CONTEXT:
    {context}
    
    QUESTION:
    {question}
    
    Based on the above context, provide a comprehensive answer that is appropriate for the user's expertise level and aligned with their current task and goal. If the information is not available in the provided context, clearly state that and provide general guidance based on your knowledge.
    """
    
    def chain(input_docs, question, user_context):
        context = "\n".join([doc.page_content for doc in input_docs])
        formatted_prompt = prompt_template.format(
            context=context,
            question=question,
            user_role=user_context.get('role', 'Unknown'),
            user_department=user_context.get('department', 'Unknown'),
            user_task=user_context.get('task', 'Unknown'),
            user_expertise=user_context.get('expertise', 'Unknown'),
            user_goal=user_context.get('goal', 'Unknown')
        )
        return call_gemini_api(formatted_prompt)
        
    return chain

def handle_question(question, context_mode, user_id, user_context=None):
    # Add the question to usage analytics
    add_to_analytics(user_id, "question", question)
    
    if context_mode:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            user_specific_index = f"faiss_index_{user_id}"
            
            # Try user-specific index first, fall back to general index
            try:
                vector_db = FAISS.load_local(user_specific_index, embeddings, allow_dangerous_deserialization=True)
            except:
                try:
                    vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
                except:
                    return "No uploaded data available. Answering using AI's general knowledge.\n\n" + fallback_general_ai(question, user_context)
            
            docs = vector_db.similarity_search(question)
            chain = get_conversational_chain()
            answer = chain(docs, question, user_context)
            
            # Add the answer to usage analytics
            add_to_analytics(user_id, "answer", answer)
            
            return answer
        except Exception as e:
            error_msg = f"Error processing context data: {str(e)}"
            st.error(error_msg)
            return "Encountered an error with context processing. Answering using AI's general knowledge.\n\n" + fallback_general_ai(question, user_context)
    else:
        answer = fallback_general_ai(question, user_context)
        add_to_analytics(user_id, "answer", answer)
        return answer

def fallback_general_ai(prompt, user_context=None):
    return call_gemini_api(prompt, user_context)

def save_chat_as_pdf(chat_history, user_context=None):
    pdf = FPDF()
    pdf.add_page()
    
    # Add header with metadata
    pdf.set_font("Arial", 'B', size=14)
    pdf.cell(0, 10, "LogicNest E1 Chat Transcript", ln=True, align='C')
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 10, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    
    # Add user context if available
    if user_context:
        pdf.set_font("Arial", 'B', size=12)
        pdf.cell(0, 10, "User Context:", ln=True)
        pdf.set_font("Arial", size=10)
        for key, value in user_context.items():
            pdf.cell(0, 10, f"{key.capitalize()}: {value}", ln=True)
    
    pdf.ln(5)
    
    # Add chat content
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Conversation:", ln=True)
    pdf.set_font("Arial", size=10)
    
    for chat in chat_history:
        pdf.set_font("Arial", 'B', size=10)
        pdf.cell(0, 10, "You:", ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 10, chat['user'])
        pdf.ln(2)
        
        pdf.set_font("Arial", 'B', size=10)
        pdf.cell(0, 10, "LogicNest E1:", ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 10, chat['bot'])
        pdf.ln(5)
    
    filename = f"LogicNest_E1_Chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# User management functions
def generate_user_id():
    return str(uuid.uuid4())

def save_user_context(user_id, context):
    os.makedirs("user_data", exist_ok=True)
    with open(f"user_data/{user_id}_context.json", "w") as f:
        json.dump(context, f)

def load_user_context(user_id):
    try:
        with open(f"user_data/{user_id}_context.json", "r") as f:
            return json.load(f)
    except:
        return None

def add_to_analytics(user_id, action_type, content):
    os.makedirs("analytics", exist_ok=True)
    timestamp = datetime.datetime.now().isoformat()
    
    analytics_entry = {
        "timestamp": timestamp,
        "user_id": user_id,
        "action": action_type,
        "content": content[:100] + "..." if len(content) > 100 else content  # Truncate for storage efficiency
    }
    
    with open(f"analytics/usage_log.jsonl", "a") as f:
        f.write(json.dumps(analytics_entry) + "\n")

# --- Streamlit App ---
st.set_page_config("LogicNest E1 - Enterprise", layout="wide")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "input_value" not in st.session_state:
    st.session_state.input_value = ""
if "user_id" not in st.session_state:
    st.session_state.user_id = generate_user_id()
if "onboarding_complete" not in st.session_state:
    st.session_state.onboarding_complete = False
if "onboarding_step" not in st.session_state:
    st.session_state.onboarding_step = 0
if "user_context" not in st.session_state:
    st.session_state.user_context = {
        "role": "",
        "department": "",
        "task": "",
        "expertise": "",
        "goal": ""
    }
if "context_mode" not in st.session_state:
    st.session_state.context_mode = True

# Styled UI with enterprise theme
st.markdown("""
    <style>
        /* Enterprise theme colors */
        :root {
            --primary: #2C3E50;
            --secondary: #34495E;
            --accent: #3498DB;
            --light: #ECF0F1;
            --dark: #2C3E50;
        }
        
        /* Header styling */
        .header {
            background-color: var(--primary);
            padding: 12px;
            border-radius: 8px;
            color: white;
            margin-bottom: 20px;
        }
        
        /* Chat bubble styling */
        .user-message {
            text-align: right;
            margin: 8px 0;
        }
        .user-message div {
            display: inline-block;
            background-color: var(--accent);
            color: white;
            padding: 10px 15px;
            border-radius: 15px 15px 0 15px;
            max-width: 80%;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        .bot-message {
            text-align: left;
            margin: 8px 0;
        }
        .bot-message div {
            display: inline-block;
            background-color: var(--light);
            color: var(--dark);
            padding: 10px 15px;
            border-radius: 15px 15px 15px 0;
            max-width: 80%;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        
        /* Onboarding styling */
        .onboarding-container {
            background-color: var(--light);
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            margin: 20px 0;
        }
        .onboarding-question {
            font-size: 1.2rem;
            font-weight: bold;
            margin-bottom: 10px;
        }
        
        /* Input styling */
        .stTextInput > div > input {
            border: 1px solid #ccc;
            border-radius: 20px;
            padding: 10px 15px;
            font-size: 16px;
        }
        .stButton > button {
            border-radius: 20px;
            background-color: var(--accent);
            color: white;
            padding: 5px 20px;
            font-weight: bold;
            border: none;
        }
        .stButton > button:hover {
            background-color: #2980b9;
        }
        
        /* Context Mode toggle styling */
        .context-mode-container {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 10px;
            margin-top: 5px;
        }
        .context-mode-label {
            white-space: nowrap;
            font-size: 14px;
        }
        
        /* Sidebar styling */
        .css-1d391kg {
            background-color: var(--secondary);
        }
        
        /* User context panel */
        .user-context-panel {
            background-color: var(--light);
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            font-size: 14px;
        }
        .user-context-title {
            font-weight: bold;
            margin-bottom: 5px;
            color: var(--primary);
        }
        .user-context-item {
            display: flex;
            margin-bottom: 3px;
        }
        .user-context-label {
            font-weight: bold;
            width: 100px;
        }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<div class='header'><h1 style='text-align: center;'> LogicNest E1 - Enterprise</h1></div>", unsafe_allow_html=True)

# Onboarding Process
if not st.session_state.onboarding_complete:
    st.markdown("<div class='onboarding-container'>", unsafe_allow_html=True)
    
    if st.session_state.onboarding_step == 0:
        st.markdown("<h2>Welcome to LogicNest E1!</h2>", unsafe_allow_html=True)
        st.markdown("To provide you with personalized assistance, please answer a few questions about yourself and your needs.", unsafe_allow_html=True)
        if st.button("Begin Setup"):
            st.session_state.onboarding_step = 1
            st.rerun()
    
    elif 1 <= st.session_state.onboarding_step <= len(INITIAL_QUESTIONS):
        question_index = st.session_state.onboarding_step - 1
        st.markdown(f"<div class='onboarding-question'>{INITIAL_QUESTIONS[question_index]}</div>", unsafe_allow_html=True)
        
        # For expertise level, provide a select box
        if question_index == 3:
            response = st.selectbox("Select your level:", ["Beginner", "Intermediate", "Expert"])
        else:
            response = st.text_input("Your answer:", key=f"onboarding_{question_index}")
        
        # Store the response in the appropriate context field
        context_keys = ["role", "department", "task", "expertise", "goal"]
        
        if st.button("Continue"):
            if response:
                st.session_state.user_context[context_keys[question_index]] = response
                st.session_state.onboarding_step += 1
                
                # If all questions answered, complete onboarding
                if st.session_state.onboarding_step > len(INITIAL_QUESTIONS):
                    st.session_state.onboarding_complete = True
                    save_user_context(st.session_state.user_id, st.session_state.user_context)
                
                st.rerun()
            else:
                st.error("Please provide an answer to continue.")
    
    st.markdown("</div>", unsafe_allow_html=True)

# Main application interface (only shown after onboarding)
if st.session_state.onboarding_complete:
    # Show User Context Panel
    with st.expander("Your Profile", expanded=False):
        st.markdown("<div class='user-context-panel'>", unsafe_allow_html=True)
        st.markdown("<div class='user-context-title'>Your Context Profile</div>", unsafe_allow_html=True)
        
        for key, value in st.session_state.user_context.items():
            st.markdown(f"""
                <div class='user-context-item'>
                    <span class='user-context-label'>{key.capitalize()}:</span>
                    <span>{value}</span>
                </div>
            """, unsafe_allow_html=True)
        
        if st.button("Update Profile"):
            st.session_state.onboarding_complete = False
            st.session_state.onboarding_step = 1
            st.rerun()
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Sidebar for uploads and scraping
    with st.sidebar:
        st.title("📂 Knowledge Management")
        
        tabs = st.tabs(["Upload Files", "Web Scraping", "Data Management"])
        
        with tabs[0]:
            st.header("Upload Files")
            files = st.file_uploader("Select Documents", accept_multiple_files=True)
            process_personal = st.checkbox("Store in personal knowledge base", value=True, 
                                          help="When checked, files will be processed and stored in your personal knowledge index")
            
            if st.button("Process Files"):
                if files:
                    raw = ""
                    with st.spinner("Processing files..."):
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
                        
                        if raw:
                            chunks = get_text_chunks(raw)
                            if process_personal:
                                store_name = f"faiss_index_{st.session_state.user_id}"
                            else:
                                store_name = "faiss_index"
                            create_vector_store(chunks, store_name)
                            st.success(f"Successfully processed {len(files)} file(s) into {'personal' if process_personal else 'shared'} knowledge base!")
                            add_to_analytics(st.session_state.user_id, "upload", f"Processed {len(files)} files")
                        else:
                            st.warning("No content could be extracted from the files.")
                else:
                    st.warning("Please upload files to process.")
        
        with tabs[1]:
            st.header("Web Scraping")
            scrape_url = st.text_input("Website URL")
            store_web_personal = st.checkbox("Store in personal knowledge base", value=True,
                                           help="When checked, web content will be stored in your personal knowledge index")
            
            if st.button("Scrape Content"):
                if scrape_url:
                    with st.spinner("Scraping website..."):
                        raw = scrape_website(scrape_url)
                        if raw and raw.startswith("Failed") or raw.startswith("Error"):
                            st.error(raw)
                        else:
                            chunks = get_text_chunks(raw)
                            if store_web_personal:
                                store_name = f"faiss_index_{st.session_state.user_id}"
                            else:
                                store_name = "faiss_index"
                            create_vector_store(chunks, store_name)
                            st.success(f"Successfully scraped and processed website into {'personal' if store_web_personal else 'shared'} knowledge base!")
                            add_to_analytics(st.session_state.user_id, "scrape", f"Scraped {scrape_url}")
                else:
                    st.warning("Please enter a URL to scrape.")
        
        with tabs[2]:
            st.header("Data Management")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Clear Personal Data"):
                    try:
                        user_index = f"faiss_index_{st.session_state.user_id}"
                        if os.path.exists(user_index):
                            import shutil
                            shutil.rmtree(user_index)
                            st.success("Personal knowledge base cleared!")
                            add_to_analytics(st.session_state.user_id, "clear", "Cleared personal knowledge base")
                        else:
                            st.info("No personal knowledge base exists.")
                    except Exception as e:
                        st.error(f"Error clearing data: {str(e)}")
            
            with col2:
                if st.button("Export Data"):
                    try:
                        # Create PDF of chat history
                        file_path = save_chat_as_pdf(st.session_state.chat_history, st.session_state.user_context)
                        with open(file_path, "rb") as f:
                            st.download_button("Download PDF", f, file_name=file_path)
                            add_to_analytics(st.session_state.user_id, "export", "Downloaded chat history")
                    except Exception as e:
                        st.error(f"Error exporting data: {str(e)}")
    
    # Context Mode Toggle
    col_left, col_right = st.columns([5, 1])
    with col_right:
        with st.container():
            st.markdown("<div class='context-mode-container'>", unsafe_allow_html=True)
            st.session_state.context_mode = st.checkbox(
                "Context Mode",
                value=st.session_state.context_mode,
                key="context_mode_toggle",
                help="Use uploaded/web data when enabled"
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
    
    # Chat input area
    with st.container():
        col1, col2 = st.columns([4, 1])
        with col1:
            question = st.text_input("Ask me anything:", value=st.session_state.input_value, key="question_input", placeholder="Ask your question...", label_visibility="collapsed")
        with col2:
            if st.button("Send"):
                if question:
                    answer = handle_question(question, st.session_state.context_mode, st.session_state.user_id, st.session_state.user_context)
                    st.session_state.chat_history.append({"user": question, "bot": answer})
                    st.session_state.input_value = ""
                    st.rerun()
    
