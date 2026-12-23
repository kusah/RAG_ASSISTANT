
import json
from pathlib import Path


GROUPS = [
    (
        "development",
        "What is the maximum PDF upload size?",
        [
            ("The maximum PDF upload size is 25 MB.", True, "direct"),
            ("PDF uploads are limited to 25 MB.", True, "paraphrase"),
            ("The maximum image upload size is 50 MB.", False, "entity_confusion"),
            ("The database uses SQLite.", False, "unrelated"),
            ("The maximum PDF upload size is 50 MB.", True, "direct"),
        ],
    ),
    (
        "development",
        "How long is a JWT valid?",
        [
            ("JWT tokens expire after 30 minutes.", True, "direct"),
            ("JSON Web Tokens remain valid for half an hour.", True, "paraphrase"),
            ("API requests time out after 30 seconds.", False, "entity_confusion"),
            ("Passwords are hashed using bcrypt.", False, "unrelated"),
            ("JWT validity is 60 minutes.", True, "direct"),
        ],
    ),
    (
        "development",
        "Which database does the application use?",
        [
            ("The application uses PostgreSQL.", True, "direct"),
            ("Application records are stored in a PostgreSQL database.", True, "paraphrase"),
            ("Redis is used exclusively for caching.", False, "entity_confusion"),
            ("Users must authenticate before uploading files.", False, "unrelated"),
            ("The application database is SQLite.", True, "direct"),
        ],
    ),
    (
        "development",
        "Does the API support JSON responses?",
        [
            ("The API returns JSON responses.", True, "direct"),
            ("The application programming interface returns JavaScript Object Notation.", True, "paraphrase"),
            ("The API accepts CSV uploads.", False, "entity_confusion"),
            ("The server has 8 GB of RAM.", False, "unrelated"),
            ("JSON responses are not supported by the API.", True, "direct"),
        ],
    ),
    (
        "validation",
        "How many days are backups retained?",
        [
            ("Backups are retained for 30 days.", True, "direct"),
            ("Backup copies are deleted after one month.", True, "paraphrase"),
            ("Audit logs are retained for 30 days.", False, "entity_confusion"),
            ("The service runs on Linux.", False, "unrelated"),
            ("Backups are retained for 90 days.", True, "direct"),
        ],
    ),
    (
        "validation",
        "Does the server support HTTPS?",
        [
            ("HTTPS connections are supported.", True, "direct"),
            ("Hypertext Transfer Protocol Secure is enabled.", True, "paraphrase"),
            ("The server accepts only HTTP connections.", True, "direct"),
            ("The server supports SSH connections.", False, "entity_confusion"),
            ("The server uses four CPU cores.", False, "unrelated"),
        ],
    ),
    (
        "validation",
        "What is the maximum CSV file size?",
        [
            ("CSV files must not exceed 10 MB.", True, "direct"),
            ("Comma-separated values files are limited to 10 MB.", True, "paraphrase"),
            ("Excel files must not exceed 10 MB.", False, "entity_confusion"),
            ("CSV files are encoded using UTF-8.", False, "entity_confusion"),
            ("The system supports user registration.", False, "unrelated"),
        ],
    ),
    (
        "test",
        "How long does a password reset link remain valid?",
        [
            ("Password reset links expire after 15 minutes.", True, "direct"),
            ("Users have a quarter of an hour to reset their passwords using the link.", True, "paraphrase"),
            ("Email verification links expire after 15 minutes.", False, "entity_confusion"),
            ("Passwords must contain eight characters.", False, "entity_confusion"),
            ("The application supports PDF uploads.", False, "unrelated"),
        ],
    ),
    (
        "test",
        "What does NLI do in the verification pipeline?",
        [
            ("NLI evaluates entailment and contradiction between evidence and claims.", True, "direct"),
            ("Natural language inference determines whether evidence supports a claim.", True, "paraphrase"),
            ("The reranker sorts documents by relevance.", False, "entity_confusion"),
            ("NLI model weights are cached locally.", False, "entity_confusion"),
            ("The database stores user accounts.", False, "unrelated"),
        ],
    ),
    (
        "test",
        "How many failed login attempts trigger account locking?",
        [
            ("Accounts are locked after five failed login attempts.", True, "direct"),
            ("Five unsuccessful authentication attempts disable the account.", True, "paraphrase"),
            ("Users can upload five documents.", False, "entity_confusion"),
            ("Passwords expire after 90 days.", False, "unrelated"),
            ("Accounts are locked after ten failed login attempts.", True, "direct"),
        ],
    ),
]


def create_dataset():

    dataset = []

    for split, query, candidates in GROUPS:

        for sentence, relevant, category in candidates:

            dataset.append({
                "id": f"REL-{len(dataset) + 1:03d}",
                "category": category,
                "query": query,
                "sentence": sentence,
                "relevant": relevant,
                "split": split,
            })

    return dataset


def main():

    dataset = create_dataset()

    output_path = (
        Path(__file__).resolve().parent
        / "relevance_dataset.json"
    )

    with output_path.open("x", encoding="utf-8") as file:

        json.dump(
            dataset,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("Dataset created:", output_path)
    print("Total examples:", len(dataset))

    for split in ("development", "validation", "test"):

        subset = [
            item for item in dataset
            if item["split"] == split
        ]

        positive = sum(
            item["relevant"] for item in subset
        )

        print(
            f"{split}: {len(subset)} examples | "
            f"Relevant: {positive} | "
            f"Irrelevant: {len(subset) - positive}"
        )


if __name__ == "__main__":
    main()
