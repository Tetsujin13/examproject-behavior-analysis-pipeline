"""
rules.py
--------
Lightweight 5e rules retrieval utility used during action generation.

Design:
- Load pre-extracted PHB/DMG/MM page text JSON payloads.
- Token-overlap scoring for fast local relevance ranking.
- Return compact snippet references for traceability in generated rows.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[a-zA-Z']+")


@dataclass(frozen=True)
class RuleSnippet:
    source: str
    page: int
    text: str
    score: int


class Dnd5eRuleCorpus:
    """Loads extracted 5e page text and returns lightweight keyword-matched snippets."""

    FILES = {
        "PHB": "phb_pages.json",
        "DMG": "dmg_pages.json",
        "MM": "mm_pages.json",
    }

    def __init__(self, source_dir: Path) -> None:
        self._pages: list[dict] = []
        self.source_dir = source_dir
        self._load()

    def _load(self) -> None:
        # Load each source corpus once into a flat page list for quick scoring.
        for source, filename in self.FILES.items():
            path = self.source_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing rule source: {path}")
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                continue
            for row in payload:
                page = int(row.get("page", 0))
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                self._pages.append({"source": source, "page": page, "text": text})

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {t.lower() for t in TOKEN_RE.findall(text) if len(t) > 2}

    def find(self, query: str, top_k: int = 3) -> list[RuleSnippet]:
        """Return top-k keyword overlap matches for the given free-text query."""
        q_tokens = self._tokens(query)
        scored: list[RuleSnippet] = []
        for row in self._pages:
            text = row["text"]
            text_tokens = self._tokens(text[:1400])
            score = len(q_tokens.intersection(text_tokens))
            if score <= 0:
                continue
            compact = " ".join(text.split())
            scored.append(
                RuleSnippet(
                    source=row["source"],
                    page=row["page"],
                    text=compact[:220],
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def format_rule_refs(snippets: Iterable[RuleSnippet]) -> str:
    refs = [f"{snippet.source}:p{snippet.page}" for snippet in snippets]
    return "; ".join(refs)
