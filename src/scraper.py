from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from markdownify import markdownify as md
import requests


def _url_to_slug(url: str) -> str:
    parsed = urlparse(url)
    raw = f"{parsed.netloc}{parsed.path}".strip("/")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_")
    return slug or "scraped_page"


def _strip_html_noise(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup(
        ["script", "style", "noscript", "iframe", "svg", "nav", "header", "footer"]
    ):
        tag.decompose()

    # Remove legacy spacer/layout tables while keeping real data tables
    for table in list(soup.find_all("table")):
        text = " ".join(table.get_text(" ", strip=True).split())
        links = table.find_all("a")
        cells = table.find_all(["td", "th"])
        if not text:
            table.decompose()
        elif len(cells) >= 12 and len(text) < 120:
            table.decompose()
        elif links and len(links) == len(cells) and len(text) < 250:
            table.decompose()

    return soup


def clean_markdown_text(md_text: str) -> str:
    lines = []
    blank_run = 0

    for raw_line in md_text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()

        # Drop markdown table alignment/separator rows
        if re.fullmatch(r"[|\-:\s]+", line):
            continue

        # Collapse bloated pipe rows (e.g., legacy HTML grid spacers)
        if line.count("|") >= 4:
            cells = [c.strip() for c in line.split("|") if c.strip()]
            non_link_cells = [
                c
                for c in cells
                if not re.fullmatch(r"\*{0,2}\[[^\]]+\]\([^)]+\)\*{0,2}", c)
            ]
            if not cells:
                continue
            if len(cells) >= 8 and len(non_link_cells) <= 1:
                continue
            line = " | ".join(cells)

        if not line:
            blank_run += 1
            if blank_run <= 2:
                lines.append("")
            continue

        blank_run = 0
        lines.append(line)

    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def _extract_title(soup: BeautifulSoup, fallback_url: str) -> str:
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split()).strip()
        if title:
            return title
    h1 = soup.find("h1")
    if h1:
        title = " ".join(h1.get_text(" ", strip=True).split()).strip()
        if title:
            return title
    return fallback_url


def scrape_url_to_markdown(
    url: str,
    output_dir: str = "data/raw",
    timeout: int = 25,
    filename: Optional[str] = None,
) -> Path:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or resp.encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "html.parser")
    title = _extract_title(soup, url)
    soup = _strip_html_noise(soup)

    main_node = soup.find("main") or soup.body or soup
    raw_md = md(str(main_node), heading_style="ATX")
    cleaned_md = clean_markdown_text(raw_md)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_name = filename or f"{_url_to_slug(url)}.md"
    if not target_name.endswith(".md"):
        target_name = f"{target_name}.md"
    out_path = out_dir / target_name

    scraped_at = datetime.now(timezone.utc).isoformat()
    safe_title = title.replace('"', '\\"')
    frontmatter = (
        "---\n"
        f'source_url: "{url}"\n'
        f'title: "{safe_title}"\n'
        f'scraped_at: "{scraped_at}"\n'
        "---\n\n"
    )

    out_path.write_text(frontmatter + cleaned_md + "\n", encoding="utf-8")
    return out_path