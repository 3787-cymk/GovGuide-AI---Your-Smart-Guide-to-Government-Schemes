from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from pydantic import BaseModel
import logging
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import tempfile

import configs.config as config
import scraper
import processing.documents as document_processing

from stores.chroma import store_embeddings as store_embeddings_chroma
from stores.faiss_store import store_embeddings_faiss
from stores.retriever_builder import build_advanced_retriever

from chains.graph import build_workflow
from processing.nlp_utils import BigramLanguageModel

import speech_to_text.gemini as gemini

# Gemini SDK
import google.generativeai as genai


# -----------------------------
# FastAPI INIT
# -----------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# -----------------------------
# ENV CONFIG
# -----------------------------

from llm_setup.builder import get_llm
llm = get_llm()


# -----------------------------
# OPTIONAL SCRAPER
# -----------------------------

if config.START_WEB_SCRAPING_MYSCHEMES:
    scraper.scrape_and_store_to_json_file()


# -----------------------------
# LOAD DOCUMENTS
# -----------------------------

raw_documents = document_processing.load_json_to_langchain_document_schema(
    "myschemes_scraped.json"
)

if config.USE_PARENT_CHILD:
    split_docs = []
else:
    split_docs = document_processing.split_documents(raw_documents)


# -----------------------------
# VECTOR STORE
# -----------------------------

if config.VECTOR_STORE_TYPE == "faiss":
    base_store = store_embeddings_faiss(
        split_docs if not config.USE_PARENT_CHILD else [],
        config.EMBEDDINGS
    )
else:
    base_store = store_embeddings_chroma(
        split_docs if not config.USE_PARENT_CHILD else [],
        config.EMBEDDINGS
    )


# -----------------------------
# ADVANCED RETRIEVER
# -----------------------------

retriever = build_advanced_retriever(
    base_vectorstore=base_store,
    raw_documents=raw_documents,
    chunks=split_docs,
    embeddings=config.EMBEDDINGS
)


# -----------------------------
# LANGGRAPH WORKFLOW
# -----------------------------

rag_workflow = build_workflow(retriever)


# -----------------------------
# LANGUAGE MODEL SCHEMA
# -----------------------------

class Language(BaseModel):
    text: str
    language: str
    language_code: str


# -----------------------------
# CHAT ENDPOINT
# -----------------------------

@app.post("/chat")
async def chat(
    text: str = Form(...),
    language: str = Form("en-US"),
    image: Optional[UploadFile] = File(None)
):
    try:
        user_input = text
        image_caption = ""

        if image:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
                content = await image.read()
                temp.write(content)
                temp.flush()
                uploaded_file = genai.upload_file(temp.name)
                vision_model = genai.GenerativeModel("gemini-1.5-flash")
                resp = vision_model.generate_content([
                    uploaded_file,
                    "Describe this image related to Indian agriculture, infrastructure or government schemes."
                ])
                image_caption = resp.text
                os.remove(temp.name)

        initial_state = {
            "question": user_input,
            "original_language": language,
            "translated_question": "",
            "retrieved_docs": [],
            "final_answer": "",
            "token_usage": 0,
            "is_jailbreak": False,
            "image_caption": image_caption
        }

        result_state = rag_workflow.invoke(initial_state)

        if result_state.get("is_jailbreak"):
            return {
                "response": "I cannot answer this request due to safety restrictions.",
                "tokens_used": result_state.get("token_usage", 0)
            }

        answer = result_state.get("final_answer", "No answer found.")
        tokens = result_state.get("token_usage", 0)

        # Text to Speech
        gemini.tts(answer, language)

        return {
            "response": answer,
            "tokens_used": tokens,
            "image_caption": image_caption if image else None
        }

    except Exception as e:
        import traceback
        logger.error(f"Error in chat: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"FATAL_ERROR_V2: {str(e)}"
        )


# -----------------------------
# BIGRAM MODEL DEMO
# -----------------------------

@app.post("/bigram")
async def generate_bigram(
    corpus: str = Form(...),
    start_word: str = Form(...),
    length: int = Form(20)
):

    model = BigramLanguageModel()
    model.train(corpus)

    generated = model.generate(start_word, length)

    return {
        "generated_text": generated
    }


# -----------------------------
# AUDIO DOWNLOAD
# -----------------------------

@app.get("/download")
def download_file():

    file_path = "output.mp3"

    return FileResponse(
        file_path,
        media_type="audio/mpeg",
        filename="output.mp3"
    )


# -----------------------------
# RUN SERVER
# -----------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )