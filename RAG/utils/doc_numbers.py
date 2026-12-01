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
