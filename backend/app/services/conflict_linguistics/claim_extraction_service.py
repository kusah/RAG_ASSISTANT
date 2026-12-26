
from dataclasses import dataclass
from functools import lru_cache

import spacy


MODEL_NAME = "en_core_web_sm"

MAX_CLAIM_LENGTH = 2000

SUBJECT_DEPENDENCIES = {
    "nsubj",
    "nsubjpass",
    "csubj",
    "csubjpass",
}

OBJECT_DEPENDENCIES = {
    "dobj",
    "obj",
    "attr",
    "acomp",
    "oprd",
    "dative",
}


@dataclass(frozen=True)
class NumericFeature:

    text: str
    head: str
    dependency: str
    governor: str


@dataclass(frozen=True)
class EntityHint:

    text: str
    label: str


@dataclass(frozen=True)
class ClaimFeatures:

    original_text: str

    subject: str | None

    subject_head: str | None

    predicate: str

    objects: tuple[str, ...]

    numeric_features: tuple[NumericFeature, ...]

    negated: bool

    modals: tuple[str, ...]

    context_phrases: tuple[str, ...]

    entity_hints: tuple[EntityHint, ...]

    complex_structure: bool


@lru_cache(maxsize=1)
def get_nlp_model():

    nlp = spacy.load(MODEL_NAME)

    if not nlp.has_pipe("parser"):
        raise RuntimeError(
            "Dependency parser is unavailable."
        )

    return nlp


def normalize_phrase(tokens):

    return " ".join(
        token.text
        for token in tokens
        if not token.is_punct
    ).strip()


def extract_subject_phrase(doc, subject):

    for chunk in doc.noun_chunks:

        if chunk.root.i == subject.i:

            return normalize_phrase(
                token
                for token in chunk
                if token.dep_ != "det"
            )

    return normalize_phrase(subject.subtree)


def extract_claim_features(text: str) -> ClaimFeatures:

    if not isinstance(text, str):
        raise TypeError(
            "Claim must be a string."
        )

    text = text.strip()

    if not text:
        raise ValueError(
            "Claim cannot be empty."
        )

    if len(text) > MAX_CLAIM_LENGTH:
        raise ValueError(
            "Claim exceeds maximum length."
        )

    nlp = get_nlp_model()

    doc = nlp(text)

    sentences = list(doc.sents)

    if len(sentences) != 1:
        raise ValueError(
            "Expected exactly one sentence."
        )

    root = sentences[0].root

    subjects = [
        child
        for child in root.children
        if child.dep_ in SUBJECT_DEPENDENCIES
    ]

    subject = None
    subject_head = None

    if len(subjects) == 1:

        subject = extract_subject_phrase(
            doc,
            subjects[0],
        )

        subject_head = subjects[0].lemma_

    objects = tuple(
        normalize_phrase(child.subtree)
        for child in root.children
        if child.dep_ in OBJECT_DEPENDENCIES
    )

    numeric_features = tuple(
        NumericFeature(
            text=token.text,
            head=token.head.text,
            dependency=token.dep_,
            governor=token.head.head.text,
        )
        for token in doc
        if token.like_num
    )

    negated = any(
        child.dep_ == "neg"
        for child in root.children
    )

    modals = tuple(
        child.lemma_
        for child in root.children
        if child.tag_ == "MD"
    )

    context_phrases = tuple(
        normalize_phrase(token.subtree)
        for token in doc
        if token.dep_ in {
            "prep",
            "advcl",
        }
    )

    entity_hints = tuple(
        EntityHint(
            text=entity.text,
            label=entity.label_,
        )
        for entity in doc.ents
    )

    complex_structure = (
        len(subjects) != 1
        or any(
            token.dep_ in {
                "advcl",
                "relcl",
                "ccomp",
                "xcomp",
                "conj",
            }
            for token in doc
        )
    )

    return ClaimFeatures(
        original_text=text,
        subject=subject,
        subject_head=subject_head,
        predicate=root.lemma_,
        objects=objects,
        numeric_features=numeric_features,
        negated=negated,
        modals=modals,
        context_phrases=context_phrases,
        entity_hints=entity_hints,
        complex_structure=complex_structure,
    )
