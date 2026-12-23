
import re
import unicodedata

from dataclasses import dataclass


ENTITY_ALIASES = {
    "PDF": (
        "pdf",
        "pdfs",
        "portable document format",
    ),
    "SQL": (
        "sql",
        "structured query language",
    ),
    "DBMS": (
        "dbms",
        "database management system",
        "database management systems",
    ),
    "API": (
        "api",
        "apis",
        "application programming interface",
        "application programming interfaces",
    ),
    "HTTP": (
        "http",
        "hypertext transfer protocol",
    ),
    "HTTPS": (
        "https",
        "hypertext transfer protocol secure",
    ),
    "JWT": (
        "jwt",
        "jwts",
        "json web token",
        "json web tokens",
    ),
    "JSON": (
        "json",
        "javascript object notation",
    ),
    "CSV": (
        "csv",
        "comma separated values",
        "comma-separated values",
    ),
    "RAG": (
        "rag",
        "retrieval augmented generation",
        "retrieval-augmented generation",
    ),
    "NLI": (
        "nli",
        "natural language inference",
    ),
    "LLM": (
        "llm",
        "llms",
        "large language model",
        "large language models",
    ),
}


@dataclass(frozen=True)
class EntityRelevanceResult:

    required_entities: tuple[str, ...]
    matched_entities: tuple[str, ...]
    missing_entities: tuple[str, ...]
    is_relevant: bool


def normalize_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = text.casefold()

    return " ".join(text.split())


def build_alias_patterns() -> dict:

    patterns = {}

    for entity, aliases in ENTITY_ALIASES.items():

        normalized_aliases = {
            normalize_text(alias)
            for alias in aliases
        }

        ordered_aliases = sorted(
            normalized_aliases,
            key=lambda alias: (
                -len(alias),
                alias,
            ),
        )

        alternatives = "|".join(
            re.escape(alias)
            for alias in ordered_aliases
        )

        patterns[entity] = re.compile(
            rf"(?<!\w)(?:{alternatives})(?!\w)"
        )

    return patterns


ENTITY_PATTERNS = build_alias_patterns()


def extract_entities(
    text: str,
) -> tuple[str, ...]:

    normalized = normalize_text(text)

    entities = [
        entity
        for entity, pattern in ENTITY_PATTERNS.items()
        if pattern.search(normalized)
    ]

    return tuple(sorted(entities))


def extract_query_entities(
    query: str,
) -> tuple[str, ...]:

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    return extract_entities(query)


def evaluate_entity_relevance(
    query: str,
    sentence: str,
) -> EntityRelevanceResult:

    if not isinstance(sentence, str):
        raise TypeError("Sentence must be a string.")

    if not sentence.strip():
        raise ValueError("Sentence cannot be empty.")

    required = extract_query_entities(query)

    available = set(
        extract_entities(sentence)
    )

    matched = tuple(
        entity
        for entity in required
        if entity in available
    )

    missing = tuple(
        entity
        for entity in required
        if entity not in available
    )

    return EntityRelevanceResult(
        required_entities=required,
        matched_entities=matched,
        missing_entities=missing,
        is_relevant=not missing,
    )
