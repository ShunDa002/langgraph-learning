from langchain.tools import tool
import requests
from dotenv import load_dotenv
import os
from tavily import TavilyClient
from rich import print
from bs4 import BeautifulSoup
from readability import Document
import trafilatura
import re

import ipaddress
import socket
from html import unescape
from urllib.parse import urlparse


load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def web_search(query: str) -> str:
    """
    Search the web for recent and reliable information on a topic. Returns Titles, URLs, and Snippets of the top 5 results.
    """

    search_results = tavily.search(query=query, max_results=3)
    # print("SEARCH RESULT:\n\n", search_results)
    # print("\n\n" + "="*50 + "\n\n")

    output = []
    for r in search_results["results"]:
        output.append({"title": r["title"], "url": r["url"], "snippet": r["content"][:300]})
    return output


# def scrape_url(url: str):
#     """
#     Scrape and extract clean readable content from a URL.
#     Uses multiple extraction strategies for better reliability.
#     """


def scrape_url(url: str, timeout: int = 20) -> str:
    """
    Download a webpage and extract clean, readable plain text.

    Extraction priority:
        1. Trafilatura
        2. Readability
        3. Semantic HTML elements
        4. Full-page BeautifulSoup fallback

    Required packages:
        pip install requests beautifulsoup4 readability-lxml trafilatura lxml

    Args:
        url: HTTP or HTTPS URL to scrape.
        timeout: Maximum number of seconds to wait for the server.

    Returns:
        Clean plain text extracted from the webpage.

    Raises:
        ValueError: If the URL is invalid or no readable text is found.
        requests.RequestException: If the webpage cannot be downloaded.
    """
    import html
    import re
    from urllib.parse import urlparse

    import requests
    import trafilatura
    from bs4 import BeautifulSoup, Comment
    from readability import Document

    # Validate the URL before sending a request.
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("A valid HTTP or HTTPS URL is required.")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "text/plain;q=0.8,*/*;q=0.7"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=timeout,
        allow_redirects=True,
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if content_type and not any(
        supported in content_type
        for supported in ("text/html", "application/xhtml+xml", "text/plain")
    ):
        raise ValueError(f"Unsupported content type: {content_type}")

    # requests normally detects encoding automatically. apparent_encoding is
    # useful when the server omits or misreports the character set.
    if not response.encoding or response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding

    raw_html = response.text
    candidates = []

    # Strategy 1: Trafilatura is generally effective at identifying the main
    # article while excluding menus, advertisements, and page chrome.
    try:
        extracted = trafilatura.extract(
            raw_html,
            url=response.url,
            output_format="txt",
            include_comments=False,
            include_tables=True,
            include_links=False,
            include_images=False,
            favor_precision=True,
            deduplicate=True,
        )
        if extracted:
            candidates.append(extracted)
    except Exception:
        pass

    # Strategy 2: Readability scores DOM sections and returns the most likely
    # main-content HTML. BeautifulSoup then converts it to plain text.
    try:
        readable_html = Document(raw_html).summary(html_partial=True)
        readable_soup = BeautifulSoup(readable_html, "lxml")
        readable_text = readable_soup.get_text(separator="\n", strip=True)
        if readable_text:
            candidates.append(readable_text)
    except Exception:
        pass

    # Prepare a cleaned DOM for the remaining BeautifulSoup strategies.
    soup = BeautifulSoup(raw_html, "lxml")

    for node in soup.find_all(
        [
            "script",
            "style",
            "noscript",
            "template",
            "svg",
            "canvas",
            "iframe",
            "form",
            "button",
            "input",
            "select",
            "textarea",
            "nav",
            "footer",
            "aside",
        ]
    ):
        node.decompose()

    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()

    # Strategy 3: Prefer semantic content containers.
    try:
        semantic_node = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
        )

        if semantic_node:
            semantic_text = semantic_node.get_text(separator="\n", strip=True)
            if semantic_text:
                candidates.append(semantic_text)
    except Exception:
        pass

    # Strategy 4: Fall back to the cleaned body or complete document.
    try:
        fallback_node = soup.body or soup
        fallback_text = fallback_node.get_text(separator="\n", strip=True)
        if fallback_text:
            candidates.append(fallback_text)
    except Exception:
        pass

    if not candidates:
        raise ValueError("No readable text could be extracted from the URL.")

    # Earlier strategies are more precise. Prefer the first substantial result;
    # otherwise use the longest available candidate.
    substantial = [
        candidate for candidate in candidates
        if len(candidate.split()) >= 80
    ]
    text = substantial[0] if substantial else max(candidates, key=len)

    # Decode entities and normalize Unicode spacing and line endings.
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize whitespace while preserving readable paragraph breaks.
    cleaned_lines = []
    previous_line = None

    for line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()

        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Remove immediately repeated lines, which commonly come from menus,
        # responsive duplicates, or overlapping extraction containers.
        if line != previous_line:
            cleaned_lines.append(line)
            previous_line = line

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        raise ValueError("The webpage did not contain readable plain text.")

    return text