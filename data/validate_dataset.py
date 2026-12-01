
import json
from pathlib import Path
from urllib.parse import urlparse


DATA_DIR = Path(__file__).resolve().parent

INCIDENT_FIELDS = {
    "incident_id",
    "title",
    "language",
    "framework",
    "environment",
    "category",
    "error_type",
    "severity",
    "error_message",
    "description",
    "root_cause",
    "solution",
    "verification",
    "keywords",
    "source_type",
    "source_url",
}

DOCUMENT_FIELDS = {
    "document_id",
    "title",
    "language",
    "framework",
    "environment",
    "category",
    "content",
    "keywords",
    "source_type",
    "source_url",
}

DEPENDENCY_FIELDS = {
    "source",
    "relationship",
    "target",
}


def load_json(filename):

    path = DATA_DIR / filename

    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError(
            f"{filename} must contain a non-empty list."
        )

    return records


def validate_records(records, required_fields, id_field=None):

    seen_ids = set()

    for index, record in enumerate(records, start=1):

        if not isinstance(record, dict):
            raise ValueError(
                f"Record {index} must be a dictionary."
            )

        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"Record {index}: Missing fields {sorted(missing)}"
            )

        for field in required_fields:

            value = record[field]

            if field == "keywords":

                if (
                    not isinstance(value, list)
                    or not value
                    or not all(
                        isinstance(word, str) and word.strip()
                        for word in value
                    )
                ):
                    raise ValueError(
                        f"Record {index}: Invalid keywords"
                    )

            else:

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Record {index}: Invalid {field}"
                    )

        if id_field:

            record_id = record[id_field]

            if record_id in seen_ids:
                raise ValueError(
                    f"Duplicate ID: {record_id}"
                )

            seen_ids.add(record_id)

        if "source_url" in required_fields:

            url = urlparse(record["source_url"])

            if url.scheme not in {"http", "https"} or not url.netloc:
                raise ValueError(
                    f"Record {index}: Invalid source URL"
                )

    return True


def validate_dependencies(records):

    validate_records(records, DEPENDENCY_FIELDS)

    seen = set()

    allowed_relationships = {
        "USES",
        "DEPENDS_ON",
        "REQUIRES",
        "CALLS",
    }

    for record in records:

        relationship = record["relationship"]

        if relationship not in allowed_relationships:
            raise ValueError(
                f"Invalid relationship: {relationship}"
            )

        edge = (
            record["source"],
            relationship,
            record["target"],
        )

        if edge in seen:
            raise ValueError(
                f"Duplicate dependency: {edge}"
            )

        seen.add(edge)

    return True


def validate_all():

    incidents = load_json("incidents.json")
    documents = load_json("documentation.json")
    dependencies = load_json("dependencies.json")

    validate_records(
        incidents,
        INCIDENT_FIELDS,
        "incident_id"
    )

    validate_records(
        documents,
        DOCUMENT_FIELDS,
        "document_id"
    )

    validate_dependencies(dependencies)

    print("=" * 50)
    print("BugTrace AI - Knowledge Base Validation")
    print("=" * 50)

    print(f"[PASS] Incident records: {len(incidents)}")
    print(f"[PASS] Documentation records: {len(documents)}")
    print(f"[PASS] Dependency records: {len(dependencies)}")

    total = (
        len(incidents)
        + len(documents)
        + len(dependencies)
    )

    print("-" * 50)
    print(f"Total knowledge records: {total}")
    print("All datasets validated successfully.")

    return True


if __name__ == "__main__":
    validate_all()
