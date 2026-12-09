import re

NUMBER_WORDS = frozenset(
    """zero one two three four five six seven eight nine ten eleven twelve
    thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty
    forty fifty sixty seventy eighty ninety hundred thousand million billion
    trillion""".split()
)
CURRENCY = {"$": "dollars", "£": "pounds", "€": "euros", "%": "percent"}
DIGIT_RUN = r"\d+(?:[.,]\d+)*"


def normalize_words(text):
    """Normalize transcript text using the fixture coverage rule."""
    normalized = text.lower()
    for symbol, unit in CURRENCY.items():
        normalized = re.sub(
            re.escape(symbol) + r"(" + DIGIT_RUN + r")",
            r"\1 " + unit,
            normalized,
        )
    normalized = re.sub(r"[^a-z0-9 ]", " ", normalized)
    words = normalized.split()
    folded = []
    in_number = False
    for word in words:
        is_number = any(character.isdigit() for character in word) or word in NUMBER_WORDS
        if is_number:
            if not in_number:
                folded.append("<num>")
                in_number = True
        else:
            folded.append(word)
            in_number = False
    return folded


def coverage_alignment(transcript, decoded):
    """Describe transcript coverage with deterministic Needleman-Wunsch alignment."""
    transcript_words = normalize_words(transcript)
    decoded_words = normalize_words(decoded)
    rows = len(transcript_words)
    columns = len(decoded_words)
    scores = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        scores[row][0] = -row
    for column in range(1, columns + 1):
        scores[0][column] = -column
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            diagonal = scores[row - 1][column - 1] + (
                1 if transcript_words[row - 1] == decoded_words[column - 1] else 0
            )
            transcript_gap = scores[row - 1][column] - 1
            decoded_gap = scores[row][column - 1] - 1
            scores[row][column] = max(diagonal, transcript_gap, decoded_gap)

    exact_matches = substitutions = uncovered = insertions = 0
    row, column = rows, columns
    while row or column:
        diagonal = None
        if row and column:
            diagonal = scores[row - 1][column - 1] + (
                1 if transcript_words[row - 1] == decoded_words[column - 1] else 0
            )
        if diagonal is not None and scores[row][column] == diagonal:
            if transcript_words[row - 1] == decoded_words[column - 1]:
                exact_matches += 1
            else:
                substitutions += 1
            row -= 1
            column -= 1
            continue
        if row and scores[row][column] == scores[row - 1][column] - 1:
            uncovered += 1
            row -= 1
            continue
        if column and scores[row][column] == scores[row][column - 1] - 1:
            insertions += 1
            column -= 1
            continue
        raise RuntimeError("coverage alignment traceback is inconsistent")

    covered = exact_matches + substitutions
    closing_matches = (
        len(transcript_words) >= 3
        and len(decoded_words) >= 3
        and transcript_words[-3:] == decoded_words[-3:]
    )
    return {
        "transcript_words": len(transcript_words),
        "decode_words": len(decoded_words),
        "exact_matches": exact_matches,
        "substitutions": substitutions,
        "uncovered": uncovered,
        "insertions": insertions,
        "covered": covered,
        "closing_matches": closing_matches,
        "accepted": uncovered == 0 and closing_matches,
    }


def word_agreement(transcript, decoded):
    """Return a textual account of how much transcript speech a decode covers."""
    result = coverage_alignment(transcript, decoded)
    verdict = "covers" if result["accepted"] else "does not cover"
    return (
        f"{verdict} {result['covered']} of {result['transcript_words']} transcript words; "
        f"{result['exact_matches']} exact, {result['substitutions']} substitutions, "
        f"{result['uncovered']} uncovered, {result['insertions']} insertions; "
        f"closing words match: {str(result['closing_matches']).lower()}"
    )
