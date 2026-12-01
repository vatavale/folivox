"""Bracketed book text, the way a narrator reads it.

A bracketed note about the printed page (an illustration, figure, plate or footnote) is not read; a footnote number
(``[12]``, ``{3}``) is not read; any other bracketed text is read without its brackets (``[sic]`` becomes "sic").
Expression tags never pass through here: they come from the markup layer and are written after the text is normalised,
so a voice that takes ``[whisper]`` as a direction only ever gets the tags a person put there.
"""
from __future__ import annotations

import re

NOTE = re.compile(r"\[\s*(?:illustrations?|figures?|fig\.|plates?|footnotes?)\b[^\[\]]*\]\s*", re.IGNORECASE)
NUMBER = re.compile(r"\[\d+\]|\{\d+\}")
OTHER = re.compile(r"\[([^\[\]]*)\]")


def brackets(text: str) -> str:
    text = NOTE.sub("", text)
    text = NUMBER.sub("", text)
    return OTHER.sub(lambda m: m.group(1).strip(), text)
