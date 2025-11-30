# AI Chatbot Project

## Overview
The AI Chatbot project (LogicNest E1) is an advanced conversational agent using state-of-the-art NLP, text embeddings, and retrieval-augmented generation (RAG). It supports interaction via web (Streamlit) and Telegram, and can ingest knowledge from documents and websites.

## Features
- Conversational AI with Google Gemini and Faiss
- Personal and shared knowledge base
- File and web scraping for knowledge ingestion
- PDF export of chat history
- User context onboarding

## Prerequisites
- **Python 3.8+** (recommended)
- **pip** (Python package manager)
- **Tesseract OCR** (for image text extraction)
- **PowerShell** (for Windows commands)

## Installation
1. **Clone the repository**
   ```powershell
   git clone <your-repo-url>
   cd "AD3X - AICHATBOT"
   ```
2. **Create a virtual environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   # If needed, also:
   pip install -r requirements2.txt
   pip install -r req.txt
   pip install -r req2.txt
   ```
4. **Install Tesseract OCR**
   - Download from: https://github.com/tesseract-ocr/tesseract
   - Add its path to your system environment variables (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`)

## Configuration
1. **Set up your `.env` file**
   - Copy `.env.example` to `.env` (if available)
   - Add your Google API key:
     ```env
     GOOGLE_API_KEY=your_google_api_key_here
     ```

## Running the Application
1. **Start the Streamlit app**
   ```powershell
   streamlit run app_e1.py
   ```
   - The app will open in your browser at `http://localhost:8501`

2. **Telegram Bot**
   - To run the Telegram bot, use:
     ```powershell
     python telegram_bot.py
     ```

## Usage
- On first launch, complete onboarding to set your user context.
- Upload files or scrape websites to build your knowledge base.
- Ask questions in the chat interface.
- Export chat history as PDF from the sidebar.

## Troubleshooting
- If you see `GOOGLE_API_KEY is missing`, check your `.env` file.
- For Tesseract errors, ensure it is installed and its path is correct.
- For missing packages, re-run `pip install -r requirements.txt`.

## License
This project is for educational and research purposes.


.env contains--GOOGLE_API_KEY=key
