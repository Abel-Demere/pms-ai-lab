"""When does a number written by the model count as one from the data?

Used by the portfolio answer check and the next-best-action explanation check.
A written number x matches a data value a when:
* they are equal up to rounding to whole units (|x - a| <= 0.5, e.g. 347,400.4 -> 347,400), or
* x is a deliberately rounded form of a: x ends in k zeros and a rounded to k digits equals x
  (347,400 -> "347,000" or "350,000"), or
* x has decimals and a rounded to that many decimals equals x (0.8452 -> "0.85").
A nearby but different figure ("347,500" for 347,400) does not match. An earlier version accepted
anything within 0.5%, which let such figures through.
"""
from __future__ import annotations

import re

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def parse(text: str) -> float:
    return float(text.replace(",", ""))


def matches(written: str, value: float) -> bool:
    x = parse(written)
    if abs(x - value) <= 0.5 + 1e-9:
        return True
    plain = written.replace(",", "")
    if "." in plain:
        decimals = len(plain.split(".", 1)[1])
        return round(value, decimals) == x
    zeros = len(plain) - len(plain.rstrip("0"))
    return zeros > 0 and x != 0 and round(value, -zeros) == x


def unsupported(text: str, allowed: set[float]) -> list[str]:
    """Numbers in text that match none of the allowed values."""
    return [n for n in NUMBER.findall(text or "") if not any(matches(n, a) for a in allowed)]
