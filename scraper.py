"""Scrape vibe coding tool pricing pages using ScrapeGraphAI + ollama."""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import litellm
from pydantic import BaseModel
from scrapegraphai.graphs import SmartScraperGraph


class PricingPlan(BaseModel):
    name: str
    price_monthly: Optional[str] = None
    price_annual: Optional[str] = None
    is_free: bool = False
    target: Optional[str] = None
    key_features: List[str] = []


class PricingPage(BaseModel):
    plans: List[PricingPlan]
    notes: Optional[str] = None

SCRAPED_DIR = Path(os.environ.get("SCRAPED_PATH", "./data/scraped"))
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
SCRAPE_MODEL = os.environ.get("SCRAPE_MODEL", "ollama/llama3.1:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "ollama/nomic-embed-text")

TOOLS = [
    {"name": "Cursor", "slug": "cursor", "url": "https://www.cursor.com/pricing"},
    {"name": "Windsurf", "slug": "windsurf", "url": "https://windsurf.com/pricing"},
    {
        "name": "GitHub Copilot",
        "slug": "github_copilot",
        # docs URL loads faster and has cleaner text than the marketing page
        "url": "https://docs.github.com/en/copilot/about-github-copilot/plans-for-github-copilot",
    },
    {"name": "Codeium", "slug": "codeium", "url": "https://codeium.com/pricing"},
    {"name": "Tabnine", "slug": "tabnine", "url": "https://www.tabnine.com/pricing"},
]

EXTRACT_PROMPT = (
    "List every pricing plan on this page. "
    "For each plan include: name, monthly price (string), annual price (string), "
    "whether it is free, who it targets, and up to 5 key features. "
    "Include pricing notes if present. "
    "Return ONLY the structured data, nothing else."
)


def _build_config(headless: bool = True) -> dict:
    # ScrapeGraphAI 2.1.1 always uses playwright; headless controls visibility only.
    # headless=True uses chromium_headless_shell (lighter, faster, installed).
    return {
        "llm": {
            "model": SCRAPE_MODEL,
            "temperature": 0,
            "base_url": OLLAMA_BASE_URL,
        },
        "embeddings": {
            "model": EMBED_MODEL,
            "base_url": OLLAMA_BASE_URL,
        },
        "headless": headless,
        "verbose": False,
    }


def _is_empty_result(result: dict) -> bool:
    """Return True if the scrape result has no usable pricing data."""
    if not isinstance(result, dict):
        return True
    plans = result.get("plans", [])
    if not plans:
        return True
    # If all plans have null/empty names, treat as empty
    named = [p for p in plans if p.get("name") and p["name"].strip()]
    return len(named) == 0


def _clean_prose(prose: str) -> str:
    """
    Pre-process exception prose from ScrapeGraphAI before passing to litellm.
    When llama3.1:8b writes a Python script instead of JSON, it embeds the page
    content in a triple-quoted string literal — extract that instead of the script.
    Also strips the 'Invalid json output: ' prefix that langchain adds.
    """
    # Strip langchain's prefix
    if "Invalid json output: " in prose:
        prose = prose.split("Invalid json output: ", 1)[1]

    # If the LLM wrote a Python script with the data in a string literal, extract it
    m = re.search(r'text\s*=\s*"""(.*?)"""', prose, re.DOTALL)
    if m:
        return m.group(1).strip()

    return prose


def _reformat_with_llm(prose: str) -> dict:
    """
    When ScrapeGraphAI's LLM returns prose instead of JSON,
    call litellm directly to convert the prose to structured pricing JSON.
    Returns {"plans": [], "notes": None} on any failure instead of raising.
    """
    content = _clean_prose(prose)
    system = (
        "You are a JSON extractor. Given text about pricing plans, "
        "return ONLY a valid JSON object — no markdown fences, no explanation, no code:\n"
        '{"plans":[{"name":"...","price_monthly":"...","price_annual":null,"is_free":false,'
        '"target":"...","key_features":["..."]}],"notes":null}'
    )
    try:
        resp = litellm.completion(
            model=f"ollama/{SCRAPE_MODEL.replace('ollama/', '')}",
            api_base=OLLAMA_BASE_URL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content[:6000]},
            ],
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        # Strip any markdown fences robustly
        if "```" in raw:
            parts = raw.split("```")
            for part in parts[1:]:
                candidate = part.lstrip("json").strip()
                if candidate.startswith("{"):
                    raw = candidate
                    break
        return json.loads(raw.strip())
    except Exception:
        return {"plans": [], "notes": None}


def scrape_tool(tool: dict) -> dict:
    """
    Scrape a single tool's pricing page.
    Tries basic mode first; falls back to playwright (headless) if result is empty.
    Returns a dict with pricing data + metadata, always saved even on error.
    """
    name, slug, url = tool["name"], tool["slug"], tool["url"]
    scraped_at = datetime.now(timezone.utc).isoformat()

    try:
        graph = SmartScraperGraph(
            prompt=EXTRACT_PROMPT,
            source=url,
            config=_build_config(headless=True),
            schema=PricingPage,
        )
        try:
            raw = graph.run()
            if isinstance(raw, PricingPage):
                result = raw.model_dump()
            elif isinstance(raw, dict):
                result = raw
            else:
                result = {"plans": [], "notes": str(raw)}
        except Exception as parse_exc:
            # LLM produced prose instead of JSON — recover via direct LiteLLM call
            prose = str(parse_exc)
            print(f"  {name}: JSON parse failed — recovering via LLM reformat")
            result = _reformat_with_llm(prose)

        if _is_empty_result(result):
            print(f"  {name}: first pass returned empty — retrying")
            graph2 = SmartScraperGraph(
                prompt=EXTRACT_PROMPT,
                source=url,
                config=_build_config(headless=True),
                schema=PricingPage,
            )
            try:
                raw2 = graph2.run()
                result = raw2.model_dump() if isinstance(raw2, PricingPage) else (raw2 if isinstance(raw2, dict) else result)
            except Exception as parse_exc2:
                result = _reformat_with_llm(str(parse_exc2))

        payload = {
            "tool_name": name,
            "tool_slug": slug,
            "url": url,
            "scraped_at": scraped_at,
            "data": result,
        }
        print(f"  {name}: OK ({len(result.get('plans', []))} plans found)")

    except Exception as exc:
        payload = {
            "tool_name": name,
            "tool_slug": slug,
            "url": url,
            "scraped_at": scraped_at,
            "error": str(exc),
            "data": None,
        }
        print(f"  {name}: ERROR — {exc}")

    SCRAPED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCRAPED_DIR / f"{slug}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def scrape_all(on_progress=None) -> list[dict]:
    """
    Scrape all 5 tools sequentially.
    Calls on_progress(slug, status) after each tool if provided.
    Returns list of payloads (including errors).
    """
    results = []
    for tool in TOOLS:
        if on_progress:
            on_progress(tool["slug"], "scraping")
        payload = scrape_tool(tool)
        status = "error" if "error" in payload else "done"
        if on_progress:
            on_progress(tool["slug"], status)
        results.append(payload)
    return results


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "cursor"
    tool = next((t for t in TOOLS if t["slug"] == target), TOOLS[0])
    print(f"Scraping {tool['name']} ({tool['url']}) ...")
    result = scrape_tool(tool)
    print(json.dumps(result, indent=2))
