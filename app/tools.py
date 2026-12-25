from __future__ import annotations

import ast
import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlparse

import httpx

logger = logging.getLogger("localai.tools")

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_USER_AGENT = "LocalAIChatFastAPI/1.2 (self-hosted open-source chatbot)"

_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 170 and float(n).is_integer() else (_ for _ in ()).throw(ValueError("factorial out of bounds")),
}
_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

# Matches standalone arithmetic/scientific expressions mixing numbers, constants, math functions, and operators
_ATOM = (
    r"(?:(?:\b(?:sqrt|sin|cos|tan|log10|log2|log|exp|abs|round|floor|ceil|factorial)\s*\([^()]{1,60}\))"
    r"|(?:\b(?:pi|e)\b)"
    r"|(?:-?\d+(?:\.\d+)?))"
)
_MATH_CANDIDATE_RE = re.compile(
    rf"(?:\(?\s*{_ATOM}\s*\)?(?:\s*(?:[+\-*/^%]|//|\*\*)\s*\(?\s*{_ATOM}\s*\)?)+)"
    r"|(?:\b(?:sqrt|sin|cos|tan|log10|log2|log|exp|abs|round|floor|ceil|factorial)\s*\([^()]{1,60}\))"
)
_DATE_OR_VERSION_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$|^\d+\.\d+\.\d+$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SearchSource:
    title: str
    url: str
    snippet: str
    domain: str

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "domain": self.domain,
        }


def _extract_domain(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
        return host.removeprefix("www.")
    except Exception:
        return ""


def _safe_eval_ast(node: ast.AST, depth: int = 0) -> float:
    if depth > 20:
        raise ValueError("Expression too deeply nested")

    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, depth + 1)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)

    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval_ast(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Unsupported unary operator")

    if isinstance(node, ast.BinOp):
        left = _safe_eval_ast(node.left, depth + 1)
        right = _safe_eval_ast(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("modulo by zero")
            return left % right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000 or abs(left) > 1e9:
                raise ValueError("Exponent too large")
            return left ** right
        raise ValueError("Unsupported binary operator")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is None or node.keywords or len(node.args) > 2:
            raise ValueError("Unsupported function call")
        args = [_safe_eval_ast(arg, depth + 1) for arg in node.args]
        return float(fn(*args))

    raise ValueError("Unsupported AST node")


def evaluate_math_in_text(text: str) -> tuple[str, str] | None:
    """Safely detect and evaluate an arithmetic/scientific math expression in user text."""
    if not text or len(text) > 500:
        return None

    # Handle "X% of Y" natural phrasing cleanly
    pct_match = re.search(r"\b(\d+(?:\.\d+)?)\s*%\s+of\s+(\d+(?:,\d{3})*(?:\.\d+)?)\b", text, re.IGNORECASE)
    if pct_match:
        pct = float(pct_match.group(1))
        base = float(pct_match.group(2).replace(",", ""))
        val = (pct / 100.0) * base
        return (f"{pct:g}% of {base:g}", _format_number(val))

    # Strip thousand-separating commas inside numbers (e.g. 1,250 * 4)
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    matches = list(_MATH_CANDIDATE_RE.finditer(normalized))
    if not matches:
        return None

    # Pick the longest candidate expression
    expr_raw = max((m.group(0).strip() for m in matches), key=len)
    if len(expr_raw) > 120 or _DATE_OR_VERSION_RE.match(expr_raw):
        return None

    # Balance unmatched trailing/leading parens
    while expr_raw.count("(") > expr_raw.count(")"):
        expr_raw += ")"
    while expr_raw.count(")") > expr_raw.count("(") and expr_raw.endswith(")"):
        expr_raw = expr_raw[:-1]

    python_expr = expr_raw.replace("^", "**")
    try:
        tree = ast.parse(python_expr, mode="eval")
        result = _safe_eval_ast(tree)
        if not math.isfinite(result):
            return None
        return (expr_raw, _format_number(result))
    except Exception:
        return None


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
        return f"{int(round(val)):,}"
    return f"{val:,.6f}".rstrip("0").rstrip(".")


def _clean_wiki_query(query: str) -> str:
    q = query.strip().rstrip("?!.")
    q = re.sub(
        r"^(?:what|who|where|when|why|how)\s+(?:is|are|was|were|did|does|do)\s+(?:the\s+|a\s+|an\s+)?",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"^(?:tell me about|explain|define|summarize)\s+", "", q, flags=re.IGNORECASE)
    return q.strip() or query.strip()


class WebSearcher:
    """Zero-API-key hybrid web search combining ddgs + official Wikipedia API."""

    def __init__(self, *, max_results: int = 4, timeout_seconds: float = 6.0, cache_ttl: int = 600) -> None:
        self.max_results = max(1, min(max_results, 6))
        self.timeout_seconds = timeout_seconds
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[float, list[SearchSource]]] = {}
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=3.0, read=timeout_seconds, write=3.0, pool=3.0),
            headers={"User-Agent": WIKIPEDIA_USER_AGENT},
            follow_redirects=True,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def search(self, query: str) -> list[SearchSource]:
        clean_q = re.sub(r"\s+", " ", query).strip()[:240]
        if not clean_q:
            return []

        cache_key = clean_q.lower()
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        ddgs_task = asyncio.create_task(self._search_ddgs(clean_q))
        wiki_task = asyncio.create_task(self._search_wikipedia(clean_q))

        ddgs_res, wiki_res = await asyncio.gather(ddgs_task, wiki_task, return_exceptions=True)

        merged: list[SearchSource] = []
        seen_urls: set[str] = set()

        for batch in (ddgs_res, wiki_res):
            if isinstance(batch, Exception) or not isinstance(batch, list):
                continue
            for item in batch:
                dedup_key = (item.url.rstrip("/").lower() if item.url else item.title.lower())
                if not dedup_key or dedup_key in seen_urls:
                    continue
                seen_urls.add(dedup_key)
                merged.append(item)
                if len(merged) >= self.max_results:
                    break
            if len(merged) >= self.max_results:
                break

        if len(self._cache) >= 100:
            oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
            del self._cache[oldest_key]
        self._cache[cache_key] = (now, merged)
        return merged

    async def _search_ddgs(self, query: str) -> list[SearchSource]:
        def _run_sync() -> list[SearchSource]:
            try:
                from ddgs import DDGS
            except ImportError:
                return []

            results: list[SearchSource] = []
            try:
                with DDGS(timeout=max(3, int(self.timeout_seconds))) as ddgs:
                    raw = ddgs.text(query, max_results=self.max_results)
                for row in raw or []:
                    title = str(row.get("title") or "").strip()
                    raw_url = str(row.get("href") or row.get("url") or "").strip()
                    body = str(row.get("body") or row.get("snippet") or "").strip()
                    if not body:
                        continue
                    url = raw_url if raw_url.startswith(("http://", "https://")) else ""
                    domain = _extract_domain(url) if url else ""
                    results.append(
                        SearchSource(
                            title=title[:100] or domain or "Web Result",
                            url=url,
                            snippet=re.sub(r"\s+", " ", body)[:260],
                            domain=domain,
                        )
                    )
            except Exception as exc:
                logger.debug("ddgs search failed (will rely on Wikipedia fallback): %s", exc)
            return results

        try:
            return await asyncio.wait_for(asyncio.to_thread(_run_sync), timeout=self.timeout_seconds)
        except Exception:
            return []

    async def _search_wikipedia(self, query: str) -> list[SearchSource]:
        wiki_q = _clean_wiki_query(query)
        try:
            resp = await self._http.get(
                WIKIPEDIA_API_URL,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": wiki_q,
                    "srlimit": 2,
                    "utf8": 1,
                    "format": "json",
                },
            )
            if resp.status_code != 200:
                return []

            data = resp.json()
            hits = (data.get("query") or {}).get("search") or []
            if not hits:
                return []

            titles = [h["title"] for h in hits if h.get("title")]
            # Fetch clean intro extracts for the top matching Wikipedia articles
            ext_resp = await self._http.get(
                WIKIPEDIA_API_URL,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 320,
                    "titles": "|".join(titles),
                    "format": "json",
                },
            )
            extracts_by_title: dict[str, str] = {}
            if ext_resp.status_code == 200:
                pages = ((ext_resp.json().get("query") or {}).get("pages") or {}).values()
                for page in pages:
                    if page.get("title") and page.get("extract"):
                        extracts_by_title[page["title"]] = re.sub(r"\s+", " ", page["extract"]).strip()

            results: list[SearchSource] = []
            for h in hits:
                title = str(h.get("title") or "").strip()
                if not title:
                    continue
                snippet = extracts_by_title.get(title) or _HTML_TAG_RE.sub("", str(h.get("snippet") or ""))
                snippet = re.sub(r"\s+", " ", snippet).strip()[:280]
                if not snippet:
                    continue
                url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                results.append(
                    SearchSource(
                        title=f"{title} — Wikipedia",
                        url=url,
                        snippet=snippet,
                        domain="en.wikipedia.org",
                    )
                )
            return results
        except Exception as exc:
            logger.debug("Wikipedia search failed: %s", exc)
            return []


def format_grounding_context(
    sources: list[SearchSource],
    math_result: tuple[str, str] | None,
) -> str:
    """Build a compact grounding context block tailored for a 0.6B local model."""
    sections: list[str] = []

    if math_result is not None:
        expr, val = math_result
        sections.append(
            f"[Verified Exact Calculation]\n{expr} = {val}\n"
            "Use this exact computed value in your answer and format it clearly in plain Markdown (avoid raw LaTeX like \\boxed)."
        )

    if sources:
        lines = ["[Live Web Search Results]"]
        total_chars = 0
        for idx, src in enumerate(sources, start=1):
            entry = f"[{idx}] {src.title} ({src.domain}): {src.snippet}"
            if total_chars + len(entry) > 1150 and idx > 1:
                break
            lines.append(entry)
            total_chars += len(entry)
        lines.append(
            "Answer using the web results above when relevant, and cite sources inline like [1]."
        )
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
