"""Paper retrieval from arXiv and OpenAlex (both free, no key needed)."""
import re
import xml.etree.ElementTree as ET
import requests

ATOM = "{http://www.w3.org/2005/Atom}"


def search_arxiv(query: str, n: int = 5) -> list[dict]:
    try:
        r = requests.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "max_results": n,
                    "sortBy": "relevance"},
            timeout=20,
        )
        root = ET.fromstring(r.text)
    except Exception:
        return []
    papers = []
    for e in root.findall(f"{ATOM}entry"):
        papers.append({
            "title": " ".join(e.findtext(f"{ATOM}title", "").split()),
            "abstract": " ".join(e.findtext(f"{ATOM}summary", "").split()),
            "year": e.findtext(f"{ATOM}published", "")[:4],
            "url": e.findtext(f"{ATOM}id", ""),
            "source": "arXiv",
        })
    return papers


def _openalex_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    words = {}
    for word, positions in inv.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words))


def search_openalex(query: str, n: int = 4) -> list[dict]:
    try:
        r = requests.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": n,
                    "filter": "has_abstract:true"},
            timeout=20,
        )
        results = r.json().get("results", [])
    except Exception:
        return []
    return [{
        "title": w.get("title") or "",
        "abstract": _openalex_abstract(w.get("abstract_inverted_index")),
        "year": str(w.get("publication_year") or ""),
        "url": w.get("doi") or w.get("id", ""),
        "source": "OpenAlex",
    } for w in results]


def dedupe(papers: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in papers:
        key = re.sub(r"\W+", "", p["title"].lower())
        if key and key not in seen and len(p["abstract"]) > 100:
            seen.add(key)
            out.append(p)
    return out
