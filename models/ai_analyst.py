"""
models/ai_analyst.py
--------------------
Handles connections to OpenAI-compatible endpoints (like Purdue GenAI)
to parse massive documents using LLMs.
"""

from openai import OpenAI
import streamlit as st

@st.cache_data(show_spinner=False, ttl=86400 * 7)
def analyze_10k_risks(text_chunk: str, api_key: str, base_url: str, model_name: str) -> str:
    """
    Feeds strict SEC 10-K text to a Llama model via an OpenAI compatible 
    REST endpoint and requests a clean markdown summary of business risks.
    """
    if not text_chunk:
        return "No text provided to analyze."
        
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        prompt = (
            "You are a sophisticated Wall Street quantitative analyst. "
            "I am providing you with raw, messy text stripped directly from a company's latest SEC 10-K filing.\n"
            "Your instruction: Identify and extract the core 'Risk Factors', competitive threats, and management warnings.\n"
            "Format your output as a clean, highly professional Markdown report with bullet points. "
            "Ignore the formatting mess and focus strictly on the financial and operational risks disclosed.\n\n"
            "--- START 10-K FRAGMENT ---\n"
            f"{text_chunk}\n"
            "--- END 10-K FRAGMENT ---\n"
        )

        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, # Low temp for factual extraction
            max_tokens=1500
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"❌ **AI Analysis Failed:** {str(e)}"
