from dotenv import load_dotenv
import os
import getpass as getpass
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
load_dotenv()

CHUNK_SIZE = 2400
CHUNK_OVERLAP = 200

BASE_URL = "https://api.myscheme.gov.in/search/v4/schemes?lang=en&q=%5B%5D&keyword=&sort=&size="
BASE_SCHEME_URL = "https://www.myscheme.gov.in/schemes/"
HEADERS = {
    'accept': 'application/json, text/plain, */*',
    'accept-language': 'en-US,en;q=0.9',
    'origin': 'https://www.myscheme.gov.in',
    'priority': 'u=1, i',
    'sec-ch-ua': '"Not/A)Brand";v="8", "Chromium";v="126", "Google Chrome";v="126"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"macOS"',
    'sec-fetch-dest': 'empty',
    'sec-fetch-mode': 'cors',
    'sec-fetch-site': 'same-site',
    'user-agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
    'x-api-key': '<add your X-API-KEY for this website'
}
TOTAL_RESULTS = 2389
MAX_SIZE = 100
# EMBEDDINGS = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2",
#     model_kwargs={"device": "cuda"},
# )

EMBEDDINGS = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)
START_WEB_SCRAPING_MYSCHEMES = False


def set_envs():
    # Only set if not already in env
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = "AIzaSyDSODxkO8p3OabyKcqG_A0Rf-_rzD8dfa8" # from original (Caution: Leaked)
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if os.getenv("LANGCHAIN_API_KEY") else "false"
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
    os.environ["LANGCHAIN_PROJECT"] = "GovtScheme-AI"

# --- Advanced Toggles ---
ACTIVE_LLM_PROVIDER = "groq" # options: "gemini", "groq", "ollama", "huggingface"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"

VECTOR_STORE_TYPE = "faiss" # options: "chroma", "faiss"
USE_HYDE = True
USE_MULTI_QUERY = True
USE_PARENT_CHILD = False
USE_ENSEMBLE_BM25 = True
