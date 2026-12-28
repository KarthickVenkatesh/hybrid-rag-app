from pathlib import Path
import re


def parse_markdown_doc(md_path: str) -> tuple[dict, str]:
    raw = Path(md_path).read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        return {"source_url": str(md_path), "title": Path(md_path).stem}, raw

    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    return meta, match.group(2).strip()