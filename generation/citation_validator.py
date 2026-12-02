
import re


def validate_citations(answer: str, retrieved_chunks: list) -> dict:

    # 1. Collect all valid source-page pairs
    valid_references = set()

    for chunk in retrieved_chunks:
        source = chunk.get("source")
        pages = chunk.get("page_numbers", chunk.get("page"))

        if not source or pages is None:
            continue

        if isinstance(pages, (list, tuple, set)):
            for page in pages:
                valid_references.add(
                    (source.strip(), str(page).strip())
                )
        else:
            valid_references.add(
                (source.strip(), str(pages).strip())
            )

    # 2. Extract citation groups
    citation_groups = re.findall(r"\(([^()]*)\)", answer)

    citations = []

    for group in citation_groups:

        # A group may contain multiple sources
        # separated by semicolons
        parts = group.split(";")

        for part in parts:

            source_match = re.search(
                r"([^(),;]+\.pdf)\s*,\s*page\s*(\d+)",
                part,
                re.IGNORECASE
            )

            if not source_match:
                continue

            source = source_match.group(1).strip()
            first_page = source_match.group(2).strip()

            citations.append((source, first_page))

            # Extract additional page numbers
            # belonging to the same source
            remaining = part[source_match.end():]

            extra_pages = re.findall(
                r",\s*(?:page\s*)?(\d+)",
                remaining,
                re.IGNORECASE
            )

            for page in extra_pages:
                citations.append((source, page.strip()))

    # 3. Validate every extracted citation
    valid_citations = []
    invalid_citations = []

    for source, page in citations:
        reference = (source, page)

        if reference in valid_references:
            valid_citations.append(reference)
        else:
            invalid_citations.append(reference)

    # 4. Return validation results
    return {
        "has_citations": len(citations) > 0,
        "total_citations": len(citations),
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "all_valid": (
            len(citations) > 0
            and len(invalid_citations) == 0
        )
    }
