import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import tiktoken
from dotenv import load_dotenv
import os
import urllib.parse
import time
import random

#for get professor cards
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# if over this threshold will ask user before submitting prompt to OpenAI API
TOKEN_THRESHOLD = 2000 # (2000 input tokens = ~$0.006)

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


from config import FACULTY_LIST_URL, HEADERS_MZFF

"""def get_professor_cards():
    response = requests.get(FACULTY_LIST_URL, headers = HEADERS_MZFF)
    response.raise_for_status() #returns error if error'd

    soup = BeautifulSoup(response.text, 'html.parser')
    #cards = soup.select('.card')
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
        
    return professors"""

def get_professor_cards():
    options = Options()
    options.add_argument("--headless=new")  #modern headless mode

    #trying chrome instead of firefox to fix potential issues
    #turns out name tag selection was the issue but keeping chrome since it works
    driver = webdriver.Chrome(options=options)
    driver.get("https://website.cs.vt.edu/people/faculty.html")

    # Wait for the faculty cards to load (class = vt-list-item-col)
    WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "vt-list-item-col"))
    )

    soup = BeautifulSoup(driver.page_source, "html.parser")
    driver.quit()

    people = soup.select("div.vt-list-item-col")
    print(f"[DEBUG] Found {len(people)} faculty profiles")

    professors = []

    for person in people:
        name_tag = person.select_one("a.vt-list-item-title-link")
        if name_tag:
            name = name_tag.get_text(strip=True)
            href = name_tag.get("href", "")
            profile_url = href if href.startswith("http") else "https://website.cs.vt.edu" + href
            name = name_tag.get_text(strip=True).replace(", bio", "").strip()
            professors.append({
                "Name": name,
                "Profile_url": profile_url
            })

    return professors


def find_prof_info(url, printInfo=False):
    try:
        response = requests.get(url, headers=HEADERS_MZFF)
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(e)
        print(f"HTTP error for {url}: {e}")
        return "HTTP Error"
    except requests.exceptions.RequestException as e:
        print(f"Request failed for {url}: {e}")
        return "Request Exception"

    soup = BeautifulSoup(response.text, 'html.parser')
    if printInfo:
        print(soup)

    return soup

def extract_research_summary(html_text, url=None, prompt_before_query=True):
    prompt = f"""
You are a research assistant helping a student identify professors with relevant research interests.
Please summarize the professors research interests in 3-4 bullet points that can be sentence length. If no relevant info exists on page, just say "No Info Available"

The following is the raw HTML text from a faculty webpage{f' ({url})' if url else ''}:

{html_text}

"""
    print(prompt)
    messages = [{"role": "user", "content": prompt}]
    tokens_used = count_tokens("gpt-4o", messages)
    print(f"Estimated tokens: {tokens_used}")

    if prompt_before_query or tokens_used > TOKEN_THRESHOLD:
        confirm = input("Proceed with API call? [y/N]: ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.")
            return "Skipped by user"

    response = client.chat.completions.create(
        model="gpt-4o",  # or "gpt-3.5-turbo" for much cheaper
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens = 500
    )

    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    return response.choices[0].message.content.strip()


def extract_research_topics(html_text, url=None, prompt_before_query=True):
    prompt = f"""
You are a research assistant helping a student identify professors with relevant research interests.
Please summarize the professors research interests in 2-4 topics of up to 5 words each.
Adhere to the following format:
- Topic 1 words
- Topic 2 info about it
- Topic 3 next line
- Topic 4 

If no relevant info exists on page, just say "No Info Available"

The following is the raw HTML text from a faculty webpage{f' ({url})' if url else ''}:

{html_text}

"""
    print(prompt)
    messages = [{"role": "user", "content": prompt}]
    tokens_used = count_tokens("gpt-4o", messages)
    print(f"Estimated tokens: {tokens_used}")

    if prompt_before_query or tokens_used > TOKEN_THRESHOLD:
        confirm = input("Proceed with API call? [y/N]: ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.")
            return "Skipped by user"

    response = client.chat.completions.create(
        model="gpt-4o",  # or "gpt-3.5-turbo" for much cheaper
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens = 200
    )

    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    return response.choices[0].message.content.strip()


def extract_ai_relevance(html_text, url=None, prompt_before_query=True):
    prompt = f"""
You are a research assistant helping a student identify professors who work in Artificial Intelligence (AI).

Please rate the relevance of the professor's research to the field of AI on a scale from 1 to 5, using the following guide:

1 = Not related to AI  
2 = Slightly related (e.g., applied math, general computing)  
3 = Somewhat related (e.g., data science, optimization, robotics)  
4 = Directly related (e.g., machine learning, NLP, computer vision)  
5 = Core AI research focus (deep learning, LLMs, cutting-edge AI methods)

The following is the raw HTML text from a faculty webpage{f' ({url})' if url else ''}:

{html_text}

Please respond with only a number from 1 to 5. If you're unsure, respond with "Unsure".
"""
    print(prompt)
    messages = [{"role": "user", "content": prompt}]
    tokens_used = count_tokens("gpt-4o", messages)
    print(f"Estimated tokens: {tokens_used}")

    if prompt_before_query or tokens_used > TOKEN_THRESHOLD:
        confirm = input("Proceed with API call? [y/N]: ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.")
            return "Skipped by user"

    response = client.chat.completions.create(
        model="gpt-4o", # or "gpt-3.5-turbo" for much cheaper
        messages=messages,
        temperature=0,
        max_tokens=10
    )

    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    return response.choices[0].message.content.strip()


def extract_location_infopage(html_text, url=None, prompt_before_query=True):
    prompt = f"""
You are a research assistant helping a student identify professors who would be a good fit as a research advisor.
These professors work at Virginia Tech. Your task is to determine their **work location** using only **specific indicators** 
such as the **professor’s office address**, **lab location**, or **explicit statements about where they work**.

⚠️ Important: Many Virginia Tech pages include boilerplate text at the bottom listing **department locations** 
or general contact info — do not use this to determine a professor’s individual location. 

Your answer must be **one of the following three options**:
- DC/NoVA
- Blacksburg
- Unsure

Only respond with one of the three options above. If there is **any ambiguity**, or no clear office/lab location mentioned, respond with **"Unsure"**. Avoid assumptions.

Here is the raw HTML text from the professor's webpage{f' ({url})' if url else ''}:

{html_text}
"""
    print(prompt)
    messages = [{"role": "user", "content": prompt}]
    tokens_used = count_tokens("gpt-4o", messages)
    print(f"Estimated tokens: {tokens_used}")

    if prompt_before_query or tokens_used > TOKEN_THRESHOLD:
        confirm = input("Proceed with API call? [y/N]: ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.")
            return "Skipped by user"

    response = client.chat.completions.create(
        model="gpt-4o",  # or "gpt-3.5-turbo" for much cheaper
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens = 100
    )

    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    return response.choices[0].message.content.strip()

def clean_html(text):
    soup = BeautifulSoup(text, 'html.parser')
    for tag in soup(['script', 'style']):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

#Not using since the extract_location_infopage() function works better now with the new website
#(See config.py for the website)

# Optional: rotate user-agents to reduce throttling risk with duckduckgo
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Mozilla/5.0 (X11; Linux x86_64)",
]

def try_request_with_backoff(request_func, max_retries=3):
    for i in range(max_retries):
        try:
            return request_func()
        except Exception as e:
            wait_time = 2 ** i + random.uniform(0.5, 1.5)
            print(f"Attempt {i+1}/{max_retries} failed: {e}")
            print(f"Retrying in {wait_time:.1f} seconds...")
            time.sleep(wait_time)
    raise Exception("Max retries exceeded")

#Not using since the extract_location_infopage() function works better now with the new website
#(See config.py for the website)
def simple_web_search(name, limVirgTech=True, max_results=3):
    query = f"{name} Virginia Tech site:vt.edu" if limVirgTech else f"{name} Virginia Tech"
    headers = {"User-Agent": random.choice(USER_AGENTS)}
    url = "https://html.duckduckgo.com/html/"
    data = {"q": query}

    try:
        response = try_request_with_backoff(lambda: requests.post(url, headers=headers, data=data, timeout=10))
    except Exception as e:
        print(f"Search request failed: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    # Trying multiple selectors
    result_links = soup.select("a.result__a") or soup.select("a.result-link") or soup.find_all("a", href=True)

    valid_results = []
    for tag in result_links:
        href = tag.get("href", "")
        if "uddg=" in href:
            valid_results.append(tag)
        if len(valid_results) >= max_results:
            break

    if not valid_results:
        print("⚠️ No valid search results found. Layout may have changed or IP is throttled.")
        return []

    snippets = []
    for r in valid_results:
        title = r.get_text(strip=True)
        raw_link = r["href"]
        parsed_url = urllib.parse.urlparse(raw_link)
        query_params = urllib.parse.parse_qs(parsed_url.query)
        actual_url = query_params.get("uddg", [None])[0]

        if not actual_url:
            print(f"Could not extract actual URL from: {raw_link}")
            snippets.append((title, raw_link, "Invalid redirect URL"))
            continue

        try:
            time.sleep(1 + random.uniform(0.5, 1.5))  # random delay 1.5 - 2.5
            page = try_request_with_backoff(lambda: requests.get(actual_url, headers=headers, timeout=8))
            page.raise_for_status()
            snippet_text = clean_html(page.text)[:1000]
            snippets.append((title, actual_url, snippet_text))
        except Exception as e:
            print(f"Failed to fetch or clean {actual_url}: {e}")
            snippets.append((title, actual_url, "Failed to retrieve content."))

    return snippets

#Not using since the extract_location_infopage() function works better now with the new website
#(See config.py for the website)
def extract_location_websearch(name, prompt_before_query=True, limVirgTech=True):
    print(f"\n--- Performing Web Search for: {name} ---\n")

    snippets = simple_web_search(name, limVirgTech=limVirgTech)
    if not snippets:
        print("No snippets to analyze.")
        return "No results"

    context_lines = []
    for i, (title, url, snippet) in enumerate(snippets, 1):
        context_lines.append(f"Result {i}:\nTitle: {title}\nURL: {url}\nContent Snippet:\n{snippet}\n")

    joined_context = "\n\n".join(context_lines)

    prompt = f"""
You are a research assistant helping a student identify professors who would be a good fit as a research advisor.
These professors work at Virginia Tech. Your task is to determine the **work location** of the professor named **{name}**.

The answer must be **one of the following three options**:
- DC/NoVA
- Blacksburg
- Unsure

Below is information scraped from webpages associated with the professor:

{joined_context}

Remember, please respond with exactly one of the 3 locations above. Don't be overly confident, remember that the main campus of 
Virginia Tech is at Blacksburg, so there may be extraneous references to Blacksburg.
"""

    print(prompt)
    messages = [{"role": "user", "content": prompt}]
    tokens_used = count_tokens("gpt-4o", messages)
    print(f"Estimated tokens: {tokens_used}")

    if prompt_before_query:
        confirm = input("Proceed with API call? [y/N]: ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.")
            return "Skipped by user"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.3,
        max_tokens=500
    )

    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    return response.choices[0].message.content.strip()

#quite accurate but not always exact?
def count_tokens(model_name, messages):
    encoding = tiktoken.encoding_for_model(model_name)
    num_tokens = 0
    for message in messages:
        num_tokens += 4  # every message has a role and content
        for key, value in message.items():
            num_tokens += len(encoding.encode(value))
    num_tokens += 2  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens