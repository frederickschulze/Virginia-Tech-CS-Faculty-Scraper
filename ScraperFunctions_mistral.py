import requests
from bs4 import BeautifulSoup

from config import FACULTY_LIST_URL, HEADERS_MZFF

OLLAMA_MODEL_NAME = "mistral"
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"

def get_professor_cards():
    response = requests.get(FACULTY_LIST_URL, headers=HEADERS_MZFF)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    name_links = soup.select('div.vt-text h3 a')

    professors = []

    for link in name_links:
        name = link.get_text(strip=True)
        href = link.get('href')

        if href and href.startswith("http"):
            professors.append({
                "Name": name,
                "Profile_url": href
            })

    return professors

def find_prof_info(url, print=False):
    response = requests.get(url, headers=HEADERS_MZFF)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    if print:
        print(soup)

    return soup

def extract_research_summary(html_text, url=None):
    prompt = f"""
You are a research assistant helping a student identify professors with relevant research interests.

The following is the raw HTML text from a faculty webpage{f' ({url})' if url else ''}:

{html_text}

Please extract a summary of the professor's research interests. 
If there's a clearly labeled "Research Interests" or similar section, extract that directly. 
If not, summarize the research based on any descriptive content you find.

Be concise (2–5 bullet points), and avoid boilerplate like education or awards.
"""

    response = query_ollama(prompt)
    return response

def query_ollama(prompt):
    response = requests.post(
        OLLAMA_ENDPOINT,
        json={
            "model": OLLAMA_MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )
    response.raise_for_status()
    return response.json()["response"].strip()