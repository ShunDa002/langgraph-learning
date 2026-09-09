def scrape_web(url: str, timeout: int = 20, max_bytes: int = 10_000_000) -> dict:
    """
    Download a web page and extract clean, readable content using multiple
    extraction strategies.

    Required packages:
        pip install requests beautifulsoup4 readability-lxml trafilatura lxml

    Returns:
        {
            "url": str,
            "final_url": str,
            "title": str,
            "author": str,
            "date": str,
            "text": str,
            "html": str,
            "method": str,
            "status_code": int
        }

    Raises:
        ValueError: For unsupported URLs or non-HTML responses.
        requests.RequestException: For network or HTTP errors.
    """
    import re
    import ipaddress
    import socket
    from urllib.parse import urlparse

    import requests
    import trafilatura
    from bs4 import BeautifulSoup
    from readability import Document

    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must be a valid HTTP or HTTPS URL.")

    # Basic SSRF protection. Applications accepting untrusted URLs should
    # additionally enforce an explicit hostname allowlist at the network layer.
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                parsed.hostname,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        }
        if any(
            ipaddress.ip_address(address).is_private
            or ipaddress.ip_address(address).is_loopback
            or ipaddress.ip_address(address).is_link_local
            or ipaddress.ip_address(address).is_multicast
            or ipaddress.ip_address(address).is_reserved
            or ipaddress.ip_address(address).is_unspecified
            for address in addresses
        ):
            raise ValueError("Private, local, reserved, or unsafe addresses are not allowed.")
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {parsed.hostname}") from exc

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; ReadableContentExtractor/1.0; "
            "+https://example.com/bot)"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        "Accept-Language": "en-US,en;q=0.8",
        "Accept-Encoding": "gzip, deflate",
    }

    with requests.get(
        url,
        headers=headers,
        timeout=timeout,
        stream=True,
        allow_redirects=True,
    ) as response:
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not any(
            value in content_type
            for value in ("text/html", "application/xhtml+xml", "text/plain")
        ):
            raise ValueError(f"Unsupported content type: {content_type}")

        chunks = []
        downloaded = 0

        for chunk in response.iter_content(chunk_size=65_536):
            if not chunk:
                continue

            downloaded += len(chunk)
            if downloaded > max_bytes:
                raise ValueError(
                    f"Response exceeds the maximum size of {max_bytes:,} bytes."
                )

            chunks.append(chunk)

        raw_content = b"".join(chunks)
        response.encoding = response.encoding or response.apparent_encoding or "utf-8"
        source_html = raw_content.decode(response.encoding, errors="replace")
        final_url = response.url
        status_code = response.status_code

    soup = BeautifulSoup(source_html, "lxml")

    title = ""
    author = ""
    published_date = ""

    title_candidates = [
        soup.find("meta", property="og:title"),
        soup.find("meta", attrs={"name": re.compile(r"^twitter:title$", re.I)}),
        soup.find("title"),
        soup.find("h1"),
    ]
    for element in title_candidates:
        if not element:
            continue
        value = element.get("content") if element.name == "meta" else element.get_text(" ")
        value = re.sub(r"\s+", " ", value or "").strip()
        if value:
            title = value
            break

    for selector in (
        'meta[name="author"]',
        'meta[property="article:author"]',
        '[rel="author"]',
        '.author',
        '.byline',
    ):
        element = soup.select_one(selector)
        if element:
            value = (
                element.get("content")
                if element.name == "meta"
                else element.get_text(" ", strip=True)
            )
            value = re.sub(r"\s+", " ", value or "").strip()
            if value:
                author = value
                break

    for selector in (
        'meta[property="article:published_time"]',
        'meta[name="date"]',
        'meta[name="pubdate"]',
        "time[datetime]",
    ):
        element = soup.select_one(selector)
        if element:
            value = element.get("content") or element.get("datetime")
            value = re.sub(r"\s+", " ", value or "").strip()
            if value:
                published_date = value
                break

    candidates = []

    # Strategy 1: Trafilatura, usually strongest for articles and news pages.
    try:
        extracted = trafilatura.extract(
            source_html,
            url=final_url,
            output_format="txt",
            include_comments=False,
            include_tables=True,
            include_links=False,
            favor_precision=True,
            deduplicate=True,
        )
        if extracted:
            candidates.append(("trafilatura", extracted, ""))
    except Exception:
        pass

    # Strategy 2: Mozilla Readability-style main-content extraction.
    try:
        document = Document(source_html)
        readable_html = document.summary(html_partial=True)
        readable_soup = BeautifulSoup(readable_html, "lxml")

        for element in readable_soup.select(
            "script, style, noscript, iframe, svg, canvas, form, "
            "button, input, nav, footer, aside"
        ):
            element.decompose()

        readable_text = readable_soup.get_text("\n", strip=True)
        if readable_text:
            candidates.append(("readability", readable_text, readable_html))

        if not title:
            title = re.sub(r"\s+", " ", document.short_title() or "").strip()
    except Exception:
        pass

    # Strategy 3: Semantic BeautifulSoup extraction.
    try:
        fallback_soup = BeautifulSoup(source_html, "lxml")

        for element in fallback_soup.select(
            "script, style, noscript, template, iframe, svg, canvas, form, "
            "button, input, select, textarea, nav, footer, header, aside, "
            "[aria-hidden='true'], .advertisement, .ads, .cookie, "
            ".cookie-banner, .popup, .modal, .newsletter, .social-share"
        ):
            element.decompose()

        main = (
            fallback_soup.find("article")
            or fallback_soup.find("main")
            or fallback_soup.find(attrs={"role": "main"})
            or fallback_soup.body
            or fallback_soup
        )

        fallback_text = main.get_text("\n", strip=True)
        fallback_html = str(main)

        if fallback_text:
            candidates.append(("beautifulsoup", fallback_text, fallback_html))
    except Exception:
        pass

    if not candidates:
        return {
            "url": url,
            "final_url": final_url,
            "title": title,
            "author": author,
            "date": published_date,
            "text": "",
            "html": "",
            "method": "none",
            "status_code": status_code,
        }

    cleaned_candidates = []

    for method, text, extracted_html in candidates:
        lines = []
        previous = None

        for line in text.splitlines():
            line = re.sub(r"[\t\r\f\v ]+", " ", line).strip()
            line = re.sub(r"\s+([,.;:!?])", r"\1", line)

            if not line or line == previous:
                continue

            lines.append(line)
            previous = line

        cleaned_text = "\n\n".join(lines).strip()

        # Reward meaningful prose and paragraph structure while slightly
        # penalizing navigation-like collections of very short lines.
        words = re.findall(r"\b[\w'-]+\b", cleaned_text, flags=re.UNICODE)
        sentences = re.findall(r"?:\s|$", cleaned_text)
        short_lines = sum(1 for line in lines if len(line.split()) <= 3)

        score = (
            len(words)
            + min(len(sentences) * 8, 800)
            + min(len(lines) * 2, 300)
            - short_lines * 2
        )

        if len(words) >= 20:
            cleaned_candidates.append(
                (score, method, cleaned_text, extracted_html)
            )

    if not cleaned_candidates:
        method, text, extracted_html = max(
            candidates,
            key=lambda item: len(item[1]),
        )
        clean_text = re.sub(r"\n{3,}", "\n\n", text).strip()
    else:
        _, method, clean_text, extracted_html = max(
            cleaned_candidates,
            key=lambda item: item[0],
        )

    return {
        "url": url,
        "final_url": final_url,
        "title": title,
        "author": author,
        "date": published_date,
        "text": clean_text,
        "html": extracted_html,
        "method": method,
        "status_code": status_code,
    }
