import os
import configs.config as config
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

def get_llm():
    """
    Returns the configured LLM based on ACTIVE_LLM_PROVIDER.
    """
    provider = config.ACTIVE_LLM_PROVIDER.lower()
    
    if provider == "ollama":
        # Local Ollama
        return ChatOllama(
            base_url=config.OLLAMA_BASE_URL,
            model=config.OLLAMA_MODEL,
            temperature=0
        )
    elif provider == "groq":
        # Groq Cloud
        # Required env var: GROQ_API_KEY
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=config.os.environ.get("GROQ_API_KEY")
        )
    elif provider == "huggingface":
        # Remote Huggingface inference endpoint
        # Required env var: HUGGINGFACEHUB_API_TOKEN
        llm = HuggingFaceEndpoint(
            repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
            temperature=0.1,
            max_new_tokens=512,
        )
        return ChatHuggingFace(llm=llm)
    else:
        # Default to Gemini (existing)
        # Required env var: GOOGLE_API_KEY
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-pro-latest", # You might also use gemma-3-4b-it if available in chat API or switch based on preference
            temperature=0,
            max_retries=2
        )
