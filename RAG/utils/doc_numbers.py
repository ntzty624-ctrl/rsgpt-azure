"""Document number patterns shared by the glossary (to leave numbers alone) and the
document index (to match numbers in queries).

Same three formats as rs-gpt sync_compare._DOC_NUMBER_RE (SIN-A01-002, C-ST-FO-4110,
S005), searched anywhere in a query and allowing spaces / no separators
("sin a01 002", "cstfo4110").
"""
import re

_SEP = r"[-\s_]?"
NUMBER_BODY = (
    r"(?P<sin>SIN" + _SEP + r"[A-Z]\d{2})" + _SEP + r"(?P<sin_n>\d{3})"
    r"|(?P<c>[A-Z]" + _SEP + r"[A-Z]{2}" + _SEP + r"[A-Z]{2})" + _SEP + r"(?P<c_n>\d+)"
    r"|(?P<s>S)(?P<s_n>\d{3,4})"
)
QUERY_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + NUMBER_BODY + r")(?![A-Za-z0-9])", re.IGNORECASE)
FULL_NUMBER_RE = re.compile(r"^(?:" + NUMBER_BODY + r")$", re.IGNORECASE)


def canonical_number(match) -> str:
    """Stored form of a matched number: 'sin a01 002' -> 'SIN-A01-002',
    'tstam5320' -> 'T-ST-AM-5320', 's005' -> 'S005'."""
    def norm(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())
    if match.group("sin"):
        return f"SIN-{norm(match.group('sin'))[3:]}-{match.group('sin_n')}"
    if match.group("c"):
        c = norm(match.group("c"))
        return f"{c[0]}-{c[1:3]}-{c[3:5]}-{match.group('c_n')}"
    return f"S{match.group('s_n')}"


def find_document_numbers(text: str) -> list:
    """Document numbers in a query (with or without dashes / spaces), in stored form, deduplicated."""
    found = []
    for m in QUERY_NUMBER_RE.finditer(text):
        number = canonical_number(m)
        if number not in found:
            found.append(number)
    return found
