
def build_metadata_filter(
    language=None,
    framework=None,
    environment=None,
    category=None
):

    conditions = []

    fields = {
        "language": language,
        "framework": framework,
        "environment": environment,
        "category": category,
    }

    for field, value in fields.items():

        if not value or value.lower() == "all":
            continue

        if field in {"framework", "environment"}:

            conditions.append({
                field: {
                    "$in": [value, "General"]
                }
            })

        else:

            conditions.append({
                field: {"$eq": value}
            })

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


def matches_filter(metadata, filters):

    if not filters:
        return True

    if "$and" in filters:

        return all(
            matches_filter(metadata, condition)
            for condition in filters["$and"]
        )

    for field, condition in filters.items():

        value = metadata.get(field)

        if "$eq" in condition:

            if value != condition["$eq"]:
                return False

        elif "$in" in condition:

            if value not in condition["$in"]:
                return False

        else:

            raise ValueError(
                f"Unsupported filter: {condition}"
            )

    return True
