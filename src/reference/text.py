"""Shared reference text normalization and canonical letter handling."""

import logging
import re
import unicodedata

import pandas as pd

CONSONANTS = set("bcdfghjklmnpqrstvwxyz")
# Keep Unicode combining marks used by IPA (for example tie bars and
# nasalization) while still replacing punctuation with spaces.
_punct = re.compile(
    r"[^\w\s'\u2019\u00C0-\u024F\u0300-\u036F\u1AB0-\u1AFF"
    r"\u1DC0-\u1DFF\u1E00-\u1EFF\u20D0-\u20FF\uFE20-\uFE2F]"
)
_ws = re.compile(r"\s+")


def text_normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = t.lower()
    t = _punct.sub(" ", t)
    t = _ws.sub(" ", t).strip()
    return t



def _append_a_to_consonant_letters(text: str) -> str:
    if text is None or pd.isna(text):
        return text
    parts = re.split(r"(\s+)", str(text))

    def transform_token(token: str) -> str:
        cleaned = re.sub(r"[^a-z]", "", token.lower())
        if not cleaned:
            return token
        first_char = cleaned[0]
        if first_char in CONSONANTS:
            if token.lower().endswith("a"):
                return token
            return f"{token}a"
        return token

    return "".join(
        transform_token(part) if idx % 2 == 0 else part
        for idx, part in enumerate(parts)
    )



def adjust_letter_canonical_text(
    df: pd.DataFrame, logger: logging.Logger
) -> pd.DataFrame:
    if "audio_type" not in df.columns or "canonical_text" not in df.columns:
        return df
    mask = df["audio_type"].astype(str).str.contains("letter", case=False, na=False)
    if not mask.any():
        return df
    logger.info("Adjusting canonical texts for %d letter row(s).", int(mask.sum()))
    out = df.copy()
    out.loc[mask, "canonical_text"] = out.loc[mask, "canonical_text"].apply(
        _append_a_to_consonant_letters
    )
    return out

