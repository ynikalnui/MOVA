import os
from functools import lru_cache
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_groq_client(model_name: str, temperature: float) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment variables.")
    
    return ChatGroq(model=model_name, temperature=temperature, api_key=api_key)

@lru_cache()
def get_orchestrator_llm() -> ChatGroq:
    return get_groq_client("llama-3.1-8b-instant", temperature=0.6)

@lru_cache()
def get_analyst_llm() -> ChatGroq:
    return get_groq_client("llama-3.3-70b-versatile", temperature=0.1)