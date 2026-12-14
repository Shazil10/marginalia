"""Conservative checks for known classes of unsupported research claims.

These detect review candidates, not general semantic correctness. They never
rewrite paper rules, infer missing values, or use benchmark reference answers.
"""

import re


def _source_matches(pages, pattern):
    matches = []
    for number, text in enumerate(pages, 1):
        for match in re.finditer(pattern, text, re.I | re.S):
            matches.append({"pdf_page": number, "quote": match.group(0)})
    return matches


def check_research_claims(description: dict, pages: tuple) -> list:
    findings = []
    facts = description["facts"]

    def flag(code, field, message, citations=()):
        findings.append({"code": code, "field": field, "outcome": "needs_review",
                         "message": message, "citations": list(citations)})

    for name, fact in facts.items():
        value = fact["value"]
        if not isinstance(value, dict):
            continue
        for key, claim in value.items():
            if claim is None:
                continue
            field = f"{name}.{key}"
            words = str(claim).strip().lower()
            if key == "recurrence" and not re.search(r"[=+*/]|\b(?:variance|squared|previous|lagged)\b", words):
                flag("recurrence_not_formula", field,
                     "Recurrence lacks mathematical update detail; frequency/name alone cannot specify calculation.",
                     fact["citations"])
            if key == "smoothing_method" and words in {
                "smoothed variant", "smoothed", "smoothing", "10-day smoothed variant", "daily",
            }:
                flag("smoothing_not_method", field,
                     "Generic smoothing wording does not specify calculable smoothing method.", fact["citations"])
            if key in {"execution_price", "fill_price"}:
                quotes = " ".join(c["quote"] for c in fact["citations"])
                # Require trade/fill action tied to a price convention in same sentence.
                sentences = re.split(r"[.!?]", quotes)
                supported = any(
                    re.search(r"\b(?:execut\w*|fill\w*|trad\w*|buy|bought|sell|sold|purchas\w*)\b", sentence, re.I)
                    and re.search(r"\b(?:open|opening|close|closing|price|vwap)\b", sentence, re.I)
                    for sentence in sentences
                )
                if not supported:
                    flag("fill_price_without_trade_evidence", field,
                         "Cited text does not explicitly connect trade execution to claimed price; data frequency is insufficient.",
                         fact["citations"])

    # Search complete source even when extractor omitted conflicting passages.
    # Local lexical patterns intentionally report candidates, never corrected rules.
    rank_high = _source_matches(pages,
        r"(?:greater|higher)\s+the\s+momentum[^.]{0,180}?(?:greater|higher)[^.]{0,100}?rank\b")
    select_low = _source_matches(pages,
        r"(?:Only\s+the\s+\d+\s+\w+\s+with\s+the|select\w*[^.]{0,60})\s+lowest\s+(?:total\s+)?rank\b")
    if rank_high and select_low:
        flag("ranking_orientation_conflict", "ranking",
             "Higher numeric rank described as favorable, but lowest rank selected. Check score signs, weights and numeric orientation together.",
             [rank_high[0], select_low[0]])

    lower_lows = _source_matches(pages, r"Lower\s+Band[^.]{0,180}?Highest\s+Low\b")
    lower_highs = _source_matches(pages, r"Lower\s+Band[^.]{0,180}?(?:Highest\s+High|sessions\s+highs)\b")
    if lower_lows and lower_highs:
        flag("band_definition_conflict", "atr_bands",
             "Lower band described using both lows and highs. Definitions need clarification; neither is silently selected.",
             [lower_lows[0], lower_highs[0]])

    for issue in description["issues"]:
        if issue["kind"] == "contradiction" and len(issue["citations"]) < 2:
            flag("contradiction_missing_second_source", f"issues.{issue['id']}",
                 "Claimed contradiction needs source evidence for both sides.", issue["citations"])
    return findings
