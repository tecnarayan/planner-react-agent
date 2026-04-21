import os
import google.generativeai as genai
import time
from google.api_core import exceptions
from google.generativeai.types import GenerationConfig

# load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Configure the API key (Google AI Studio uses GOOGLE_API_KEY; older setups use GEMINI_API_KEY)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


def _embed_task_type(task_type: str) -> str:
    """Normalize to Gemini embed_content task_type (lowercase snake_case)."""
    if not task_type:
        return "retrieval_document"
    t = task_type.strip().lower()
    if t in ("retrieval_document", "retrieval_query"):
        return t
    u = task_type.strip().upper()
    if u == "RETRIEVAL_DOCUMENT":
        return "retrieval_document"
    if u == "RETRIEVAL_QUERY":
        return "retrieval_query"
    return "retrieval_document"


def llm_embed(
    text: str,
    task_type: str = "retrieval_document",
    model_name: str = "models/gemini-embedding-001",
    title=None,
) -> list:
    """
    Return an embedding vector for `text`, or [] on failure.

    Uses the same pattern as Google's embed_content API for gemini-embedding-001.

    task_type (lowercase or legacy UPPERCASE):
      - "retrieval_document" : store / index text (results, passages). Optional `title` helps quality.
      - "retrieval_query"    : embed a search query to match against retrieval_document vectors.
    """
    if not text or not text.strip():
        return []
    tt = _embed_task_type(task_type)
    try:
        kwargs = {
            "model": model_name,
            "content": text,
            "task_type": tt,
        }
        if tt == "retrieval_document" and title is not None:
            kwargs["title"] = title
        elif tt == "retrieval_document":
            kwargs["title"] = "Episodic memory"

        resp = genai.embed_content(**kwargs)
        emb = resp.get("embedding") if isinstance(resp, dict) else getattr(resp, "embedding", None)
        return list(emb) if emb else []
    except Exception as e:
        print(f"  Embedding error: {e}")
        return []

def llm_call(system_prompt: str, user_prompt: str, model_name="gemini-2.5-flash-lite", temperature=0.2) -> str:
    max_retries = 5 # Increased retries
    base_delay = 2  # Increased base delay
    
    for attempt in range(max_retries):
        try:
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_prompt
            )
            
            config = GenerationConfig(
                temperature=temperature,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
            
            response = model.generate_content(
                user_prompt,
                generation_config=config
            )
            return response.text

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "Quota exceeded" in error_str:
                wait_time = 60 # Wait 60s for quota reset
                print(f"  Rate limit hit (Attempt {attempt+1}/{max_retries}). Waiting {wait_time}s...")
                time.sleep(wait_time)
                continue
            
            if attempt == max_retries - 1:
                print(f"LLM Call failed after {max_retries} attempts: {e}")
                return "" # Return empty string on final failure
            
            wait_time = base_delay * (2 ** attempt)
            print(f"  LLM Error: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
            
    return ""