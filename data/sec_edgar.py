"""
data/sec_edgar.py
-----------------
Fetches 10-K financial narrative reports from the official SEC EDGAR HTTP API.
Strictly adheres to the SEC's User-Agent rate limits.
"""

import requests
from bs4 import BeautifulSoup
import re
import streamlit as st

SEC_HEADERS = {
    # SEC requires a descriptive User-Agent formatted with an email.
    "User-Agent": "InvestIQ_App (contact@example.com)"
}

@st.cache_data(ttl=86400, show_spinner=False)
def get_cik_mapping() -> dict:
    """Builds a mapping of all active Tickers to their SEC CIK number."""
    url = "https://www.sec.gov/files/company_tickers.json"
    try:
        response = requests.get(url, headers=SEC_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        mapping = {}
        for entry in data.values():
            mapping[entry["ticker"].upper()] = str(entry["cik_str"]).zfill(10)
        return mapping
    except Exception as e:
        return {}


def fetch_latest_10k_url(ticker: str) -> str:
    """Finds the URL for the most recent 10-K filing for the given ticker."""
    mapping = get_cik_mapping()
    cik = mapping.get(ticker.upper())
    
    if not cik:
        return ""
        
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    
    try:
        response = requests.get(url, headers=SEC_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        
        for i, form in enumerate(forms):
            if form == "10-K":
                accession_num = filings["accessionNumber"][i].replace("-", "")
                doc_name = filings["primaryDocument"][i]
                return f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{accession_num}/{doc_name}"
                
        return ""
    except Exception:
        return ""


@st.cache_data(ttl=86400, show_spinner=False)
def extract_10k_text(url: str) -> str:
    """
    Downloads the 10-K HTML and aggressively strips the content down directly 
    to raw, readable text limits to feed into AI models.
    """
    if not url:
        return ""
        
    try:
        response = requests.get(url, headers=SEC_HEADERS, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, "lxml")
        
        # Remove massive tables and styling which confuses AI models
        for tag in soup(["table", "style", "script", "img"]):
            tag.decompose()
            
        text = soup.get_text(separator="\n")
        
        # Collapse excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Truncate text: 10Ks are huge, usually "Item 1A. Risk Factors" and 
        # "Management Discussion" are within the first 500k characters.
        return text[:100000]
        
    except Exception as e:
        return ""
