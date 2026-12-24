
import json

from pathlib import Path
from collections import Counter


OUTPUT_PATH = Path(__file__).with_name(
    "conflict_dataset.json"
)

DATASET = []


def add_pair(
    category,
    statement_a,
    statement_b,
    conflict,
    split,
    reason,
):

    DATASET.append({
        "id": f"CON-{len(DATASET) + 1:03d}",
        "category": category,
        "statement_a": statement_a,
        "statement_b": statement_b,
        "conflict": conflict,
        "split": split,
        "reason": reason,
    })


def build_dataset():

    # ==========================================
    # DEVELOPMENT — 20 PAIRS
    # ==========================================

    add_pair(
        "numerical",
        "The maximum PDF upload size is 25 MB.",
        "The maximum PDF upload size is 50 MB.",
        True, "development",
        "Same entity and attribute, different limits.",
    )

    add_pair(
        "numerical",
        "JWT tokens expire after 30 minutes.",
        "JWT tokens expire after 60 minutes.",
        True, "development",
        "Different expiration values for the same token.",
    )

    add_pair(
        "numerical",
        "Database backups are retained for 30 days.",
        "Database backups are retained for 90 days.",
        True, "development",
        "Different retention periods.",
    )

    add_pair(
        "numerical",
        "The server has exactly 8 GB of RAM.",
        "The server has exactly 16 GB of RAM.",
        True, "development",
        "Incompatible memory capacities.",
    )

    add_pair(
        "negation",
        "All uploaded documents are encrypted.",
        "Uploaded documents are not encrypted.",
        True, "development",
        "Opposite encryption assertions.",
    )

    add_pair(
        "negation",
        "Authentication is required for every upload.",
        "Authentication is not required for uploads.",
        True, "development",
        "Opposite authentication requirements.",
    )

    add_pair(
        "entity",
        "The maximum PDF upload size is 25 MB.",
        "The maximum image upload size is 50 MB.",
        False, "development",
        "Different file types.",
    )

    add_pair(
        "entity",
        "Access tokens expire after 30 minutes.",
        "Refresh tokens expire after 60 minutes.",
        False, "development",
        "Different token types.",
    )

    add_pair(
        "attribute",
        "The database backup interval is 24 hours.",
        "The database recovery time is 2 hours.",
        False, "development",
        "Different database attributes.",
    )

    add_pair(
        "attribute",
        "The API timeout is 30 seconds.",
        "The API retry interval is 5 seconds.",
        False, "development",
        "Timeout and retry interval are different.",
    )

    add_pair(
        "role",
        "Students can upload files up to 25 MB.",
        "Administrators can upload files up to 50 MB.",
        False, "development",
        "Different user roles.",
    )

    add_pair(
        "role",
        "Guests cannot download reports.",
        "Registered users can download reports.",
        False, "development",
        "Different access permissions by role.",
    )

    add_pair(
        "version",
        "Version 1 supports a maximum of 25 MB per upload.",
        "Version 2 supports a maximum of 50 MB per upload.",
        False, "development",
        "Different software versions.",
    )

    add_pair(
        "version",
        "API version 1 uses XML responses.",
        "API version 2 uses JSON responses.",
        False, "development",
        "Different API versions.",
    )

    add_pair(
        "temporal",
        "In January 2026, the upload limit was 25 MB.",
        "In February 2026, the upload limit was 50 MB.",
        False, "development",
        "Different time periods.",
    )

    add_pair(
        "temporal",
        "The server had 8 GB of RAM in 2024.",
        "The server had 16 GB of RAM in 2025.",
        False, "development",
        "Hardware capacity may change over time.",
    )

    add_pair(
        "conditional",
        "Free-plan users receive 5 GB of storage.",
        "Paid-plan users receive 50 GB of storage.",
        False, "development",
        "Different subscription conditions.",
    )

    add_pair(
        "conditional",
        "Requests are cached when caching is enabled.",
        "Requests are not cached when caching is disabled.",
        False, "development",
        "Different configuration conditions.",
    )

    add_pair(
        "paraphrase",
        "The maximum PDF upload size is 25 MB.",
        "PDF uploads are limited to 25 MB.",
        False, "development",
        "Equivalent statements.",
    )

    add_pair(
        "paraphrase",
        "Users must authenticate before uploading files.",
        "File uploads require user authentication.",
        False, "development",
        "Equivalent authentication requirements.",
    )

    # ==========================================
    # VALIDATION — 15 PAIRS
    # ==========================================

    add_pair(
        "numerical",
        "The account locks after exactly five failed login attempts.",
        "The account locks after exactly ten failed login attempts.",
        True, "validation",
        "Incompatible account lockout thresholds.",
    )

    add_pair(
        "numerical",
        "The maximum API request rate is 100 requests per minute.",
        "The maximum API request rate is 200 requests per minute.",
        True, "validation",
        "Different limits for the same request rate.",
    )

    add_pair(
        "negation",
        "The application supports offline mode.",
        "The application does not support offline mode.",
        True, "validation",
        "Opposite offline capability assertions.",
    )

    add_pair(
        "negation",
        "Audit logging is enabled.",
        "Audit logging is disabled.",
        True, "validation",
        "Opposite logging states.",
    )

    add_pair(
        "entity",
        "Audit logs are retained for 30 days.",
        "Transaction records are retained for 180 days.",
        False, "validation",
        "Different stored information types.",
    )

    add_pair(
        "entity",
        "The production server has 32 GB of RAM.",
        "The development server has 8 GB of RAM.",
        False, "validation",
        "Different servers.",
    )

    add_pair(
        "attribute",
        "The password reset link expires after 15 minutes.",
        "The password reset request takes 2 seconds.",
        False, "validation",
        "Expiration and processing duration differ.",
    )

    add_pair(
        "attribute",
        "The model has 82 million parameters.",
        "The model has 512 maximum input tokens.",
        False, "validation",
        "Different model properties.",
    )

    add_pair(
        "role",
        "Editors can modify documents.",
        "Viewers cannot modify documents.",
        False, "validation",
        "Different authorization roles.",
    )

    add_pair(
        "role",
        "Employees receive 20 days of annual leave.",
        "Interns receive 10 days of annual leave.",
        False, "validation",
        "Different employment categories.",
    )

    add_pair(
        "version",
        "Version 3 uses PostgreSQL.",
        "Version 4 uses MySQL.",
        False, "validation",
        "Different software versions.",
    )

    add_pair(
        "temporal",
        "The service was unavailable on Monday.",
        "The service was available on Tuesday.",
        False, "validation",
        "Different days.",
    )

    add_pair(
        "conditional",
        "HTTPS is required in production mode.",
        "HTTPS is not required in local development mode.",
        False, "validation",
        "Different execution environments.",
    )

    add_pair(
        "paraphrase",
        "The system supports encrypted PDF documents.",
        "Encrypted PDF files are accepted by the system.",
        False, "validation",
        "Equivalent supported capabilities.",
    )

    add_pair(
        "paraphrase",
        "The password must contain at least eight characters.",
        "The minimum password length is eight characters.",
        False, "validation",
        "Equivalent password requirements.",
    )

    # ==========================================
    # RESERVED TEST — 15 PAIRS
    # ==========================================

    add_pair(
        "numerical",
        "The session timeout is exactly 20 minutes.",
        "The session timeout is exactly 45 minutes.",
        True, "test",
        "Incompatible session timeout values.",
    )

    add_pair(
        "numerical",
        "The maximum CSV file size is 10 MB.",
        "The maximum CSV file size is 20 MB.",
        True, "test",
        "Different limits for the same file type.",
    )

    add_pair(
        "negation",
        "Multi-factor authentication is mandatory.",
        "Multi-factor authentication is optional.",
        True, "test",
        "Incompatible authentication policies.",
    )

    add_pair(
        "negation",
        "Automatic backups are enabled.",
        "Automatic backups are disabled.",
        True, "test",
        "Opposite backup configuration states.",
    )

    add_pair(
        "entity",
        "Email verification links expire after 15 minutes.",
        "Password reset links expire after 30 minutes.",
        False, "test",
        "Different link types.",
    )

    add_pair(
        "entity",
        "The embedding model has 22 million parameters.",
        "The NLI model has 82 million parameters.",
        False, "test",
        "Different ML models.",
    )

    add_pair(
        "attribute",
        "The server supports 100 concurrent connections.",
        "The server supports 1000 requests per minute.",
        False, "test",
        "Concurrency and request rate differ.",
    )

    add_pair(
        "attribute",
        "The document storage quota is 5 GB.",
        "The document upload limit is 50 MB.",
        False, "test",
        "Storage quota and upload limit differ.",
    )

    add_pair(
        "role",
        "Managers can approve expense reports.",
        "Trainees cannot approve expense reports.",
        False, "test",
        "Different organizational roles.",
    )

    add_pair(
        "role",
        "Premium members can export reports.",
        "Basic members cannot export reports.",
        False, "test",
        "Different membership roles.",
    )

    add_pair(
        "version",
        "Version 5 requires Python 3.10.",
        "Version 6 requires Python 3.12.",
        False, "test",
        "Different application versions.",
    )

    add_pair(
        "temporal",
        "The database contained 1000 records in March.",
        "The database contained 2000 records in April.",
        False, "test",
        "Different observation periods.",
    )

    add_pair(
        "conditional",
        "Files are compressed when compression is enabled.",
        "Files are not compressed when compression is disabled.",
        False, "test",
        "Different configuration conditions.",
    )

    add_pair(
        "paraphrase",
        "The application stores data in PostgreSQL.",
        "PostgreSQL is the application's data store.",
        False, "test",
        "Equivalent database assertions.",
    )

    add_pair(
        "paraphrase",
        "The system accepts a maximum of ten documents per request.",
        "Each request can contain up to ten documents.",
        False, "test",
        "Equivalent document count limits.",
    )


def validate_dataset():

    if len(DATASET) != 50:
        raise ValueError("Expected exactly 50 pairs.")

    ids = [row["id"] for row in DATASET]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate dataset IDs.")

    expected_splits = {
        "development": 20,
        "validation": 15,
        "test": 15,
    }

    actual_splits = Counter(
        row["split"] for row in DATASET
    )

    if actual_splits != expected_splits:
        raise ValueError("Invalid dataset split.")

    expected_categories = {
        "numerical": 8,
        "negation": 6,
        "entity": 6,
        "attribute": 6,
        "role": 6,
        "version": 4,
        "temporal": 4,
        "conditional": 4,
        "paraphrase": 6,
    }

    actual_categories = Counter(
        row["category"] for row in DATASET
    )

    if actual_categories != expected_categories:
        raise ValueError("Invalid category distribution.")

    seen_pairs = set()
    statement_splits = {}

    for row in DATASET:

        if type(row["conflict"]) is not bool:
            raise ValueError("Invalid conflict label.")

        for field in (
            "statement_a",
            "statement_b",
            "reason",
        ):

            if not isinstance(row[field], str):
                raise ValueError("Invalid text type.")

            if not row[field].strip():
                raise ValueError("Empty dataset text.")

        a = " ".join(
            row["statement_a"].casefold().split()
        )

        b = " ".join(
            row["statement_b"].casefold().split()
        )

        if a == b:
            raise ValueError("Identical statement pair.")

        pair = tuple(sorted((a, b)))

        if pair in seen_pairs:
            raise ValueError("Duplicate statement pair.")

        seen_pairs.add(pair)

        for statement in (a, b):

            previous_split = statement_splits.get(
                statement
            )

            if (
                previous_split is not None
                and previous_split != row["split"]
            ):
                raise ValueError(
                    "Exact statement leakage across splits."
                )

            statement_splits[statement] = row["split"]

    labels = Counter(
        row["conflict"] for row in DATASET
    )

    if labels != {True: 14, False: 36}:
        raise ValueError("Invalid class distribution.")

    print("Dataset validation: PASS")


def main():

    DATASET.clear()

    build_dataset()
    validate_dataset()

    # Exclusive creation prevents accidental overwrite.

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            DATASET,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("CONFLICT DATASET SUMMARY")
    print("=" * 60)

    print("Total pairs:", len(DATASET))

    for split in (
        "development",
        "validation",
        "test",
    ):

        rows = [
            row for row in DATASET
            if row["split"] == split
        ]

        conflicts = sum(
            row["conflict"] for row in rows
        )

        print(f"\n{split.upper()}")
        print("Total:", len(rows))
        print("Conflicts:", conflicts)
        print("Non-conflicts:", len(rows) - conflicts)

    print("\nCategory distribution:")

    for category, count in sorted(
        Counter(
            row["category"] for row in DATASET
        ).items()
    ):
        print(f"{category}: {count}")

    print("\nDataset saved:", OUTPUT_PATH)
    print("Model inference: NOT EXECUTED")
    print("Dataset creation: COMPLETED")


if __name__ == "__main__":
    main()
