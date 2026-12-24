
from time import perf_counter

import spacy


MODEL_NAME = "en_core_web_sm"


SENTENCES = [

    # Technical domain

    (
        "TECH-01",
        "The production server has 32 GB of RAM.",
    ),

    (
        "TECH-02",
        "The development server has 8 GB of RAM.",
    ),

    (
        "TECH-03",
        "Audit logs are retained for 30 days.",
    ),

    (
        "TECH-04",
        "Transaction records are retained for 180 days.",
    ),

    (
        "TECH-05",
        "The password reset link expires after 15 minutes.",
    ),

    (
        "TECH-06",
        "The password reset request takes 2 seconds.",
    ),

    # Healthcare domain

    (
        "MED-01",
        "Patient A has a body temperature of 39 degrees Celsius.",
    ),

    (
        "MED-02",
        "Patient B has a body temperature of 37 degrees Celsius.",
    ),

    # Finance domain

    (
        "FIN-01",
        "The home loan carries an annual interest rate of 8.5 percent.",
    ),

    (
        "FIN-02",
        "The personal loan carries an annual interest rate of 12 percent.",
    ),

    # Education domain

    (
        "EDU-01",
        "Undergraduate students must maintain 75 percent attendance.",
    ),

    (
        "EDU-02",
        "Postgraduate students must maintain 80 percent attendance.",
    ),

    # Research domain

    (
        "RES-01",
        "The classification model achieved 92 percent accuracy on dataset A.",
    ),

    (
        "RES-02",
        "The classification model achieved 85 percent accuracy on dataset B.",
    ),

    # Legal and policy domain

    (
        "POL-01",
        "Employees receive 20 days of annual leave.",
    ),

    (
        "POL-02",
        "Interns receive 10 days of annual leave.",
    ),

    # Negation

    (
        "NEG-01",
        "The application supports offline mode.",
    ),

    (
        "NEG-02",
        "The application does not support offline mode.",
    ),

    # Temporal context

    (
        "TIME-01",
        "The interest rate was 8 percent in January 2025.",
    ),

    (
        "TIME-02",
        "The interest rate was 9 percent in January 2026.",
    ),

    # Conditional context

    (
        "COND-01",
        "Files are encrypted when encryption is enabled.",
    ),

    (
        "COND-02",
        "Files are not encrypted when encryption is disabled.",
    ),
]


def inspect_sentence(case_id, doc):

    print("\n" + "=" * 80)
    print("CASE:", case_id)
    print("TEXT:", doc.text)
    print("=" * 80)

    print(
        f"{'TOKEN':20}"
        f"{'LEMMA':20}"
        f"{'POS':10}"
        f"{'DEPENDENCY':15}"
        f"{'HEAD':20}"
    )

    print("-" * 85)

    for token in doc:

        print(
            f"{token.text:20}"
            f"{token.lemma_:20}"
            f"{token.pos_:10}"
            f"{token.dep_:15}"
            f"{token.head.text:20}"
        )

    subjects = [
        token.text
        for token in doc
        if token.dep_ in {
            "nsubj",
            "nsubjpass",
            "csubj",
            "csubjpass",
        }
    ]

    roots = [
        token.text
        for token in doc
        if token.dep_ == "ROOT"
    ]

    negations = [
        token.text
        for token in doc
        if token.dep_ == "neg"
    ]

    quantities = [
        token.text
        for token in doc
        if token.like_num
    ]

    print("\nSubjects:", subjects)
    print("Roots:", roots)
    print("Negations:", negations)
    print("Numeric tokens:", quantities)

    print("\nNoun chunks:")

    for chunk in doc.noun_chunks:

        print(
            f"  {chunk.text!r} | "
            f"root={chunk.root.text!r} | "
            f"dependency={chunk.root.dep_}"
        )

    print("\nNamed entities:")

    for entity in doc.ents:

        print(
            f"  {entity.text!r} | "
            f"label={entity.label_}"
        )


def main():

    print("=" * 80)
    print("VERITASRAG LINGUISTIC DIAGNOSTICS")
    print("=" * 80)

    print("spaCy version:", spacy.__version__)

    start = perf_counter()

    nlp = spacy.load(MODEL_NAME)

    load_ms = (
        perf_counter() - start
    ) * 1000

    print("Model:", MODEL_NAME)
    print("Pipeline:", nlp.pipe_names)

    print(
        f"Model loading: {load_ms:.2f} ms"
    )

    if not nlp.has_pipe("parser"):
        raise RuntimeError(
            "Dependency parser is unavailable."
        )

    # Warmup

    nlp("The system processes documents.")

    latencies = []

    for case_id, sentence in SENTENCES:

        start = perf_counter()

        doc = nlp(sentence)

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

        inspect_sentence(case_id, doc)

        print(
            f"\nInference latency: "
            f"{elapsed_ms:.3f} ms"
        )

    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY")
    print("=" * 80)

    print("Total sentences:", len(SENTENCES))

    print(
        f"Model loading: {load_ms:.2f} ms"
    )

    print(
        f"Mean inference latency: "
        f"{sum(latencies) / len(latencies):.3f} ms"
    )

    print(
        f"Minimum latency: "
        f"{min(latencies):.3f} ms"
    )

    print(
        f"Maximum latency: "
        f"{max(latencies):.3f} ms"
    )

    print("\nLinguistic diagnostics: COMPLETED")


if __name__ == "__main__":
    main()
