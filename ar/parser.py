# clara/ar/parser.py

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

class RType(Enum):
    PERP    = auto()
    ALIGN   = auto()
    PRECEDE = auto()
    IMPLY   = auto()
    EITHER  = auto()
    WHEN    = auto()
    NEGATE  = auto()

@dataclass(frozen=True)
class ParsedRule:
    rtype:     RType
    src:       str
    tgt:       str
    condition: Optional[str]   = None
    inner:     Optional[RType] = None

    def __str__(self):
        if self.rtype == RType.WHEN:
            if self.inner == RType.NEGATE:
                return f"{self.condition} → (¬{self.src} → {self.tgt})"
            return f"{self.condition} → ({self.src} {_RTYPE_TO_SYM[self.inner]} {self.tgt})"
        if self.rtype == RType.NEGATE:
            return f"¬{self.src} → {self.tgt}"
        return f"{self.src} {_RTYPE_TO_SYM[self.rtype]} {self.tgt}"

_RTYPE_TO_SYM: Dict[RType, str] = {
    RType.PERP:    "⊥",
    RType.ALIGN:   "↔",
    RType.PRECEDE: "≺",
    RType.IMPLY:   "→",
    RType.EITHER:  "∨",
    RType.NEGATE:  "¬→",
}

_SYM_TO_RTYPE: Dict[str, RType] = dict([
    ("↔",   RType.ALIGN),
    ("<->", RType.ALIGN),
    ("⊥",   RType.PERP),
    ("_|_", RType.PERP),
    ("≺",   RType.PRECEDE),
    ("-<",  RType.PRECEDE),
    ("∨",   RType.EITHER),
    ("\\/", RType.EITHER),
    ("→",   RType.IMPLY),
    ("->",  RType.IMPLY),
])

_NAME_RE   = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OP_RE     = re.compile(r"^(.+?)\s+(↔|⊥|≺|∨|→)\s+(.+)$")
_COND_RE   = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s+→\s+\((.+)\)$")

def _validate(name: str):
    if not _NAME_RE.match(name):
        raise ValueError(f"Invalid token name: {name!r}")

def _normalize(line: str) -> str:
    line = line.split("#")[0].strip()
    for old, new in [("<->","↔"),("_|_","⊥"),("\\/","∨"),("->","→"),("-<","≺"),("~","¬")]:
        line = line.replace(old, new)
    return line.strip()

def _parse_binary(expr: str) -> Tuple[str, RType, str]:
    m = _OP_RE.match(expr.strip())
    if not m:
        raise ValueError(f"Cannot parse: {expr!r}")
    lhs, op, rhs = m.group(1).strip(), m.group(2), m.group(3).strip()
    if lhs.startswith("¬"):
        if op != "→":
            raise ValueError(f"Negation requires →, got {op!r}")
        src = lhs[1:].strip()
        _validate(src); _validate(rhs)
        return src, RType.NEGATE, rhs
    _validate(lhs); _validate(rhs)
    return lhs, _SYM_TO_RTYPE[op], rhs

def _parse_line(line: str) -> Optional[ParsedRule]:
    line = _normalize(line)
    if not line:
        return None
    m = _COND_RE.match(line)
    if m:
        cond = m.group(1)
        src, inner, tgt = _parse_binary(m.group(2))
        _validate(cond)
        return ParsedRule(RType.WHEN, src, tgt, condition=cond, inner=inner)
    src, rtype, tgt = _parse_binary(line)
    return ParsedRule(rtype, src, tgt)

def parse_rules(text: str) -> List[ParsedRule]:
    rules = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        try:
            rule = _parse_line(raw)
            if rule is not None:
                rules.append(rule)
        except ValueError as e:
            raise ValueError(f"Line {lineno}: {e}") from e
    return rules

def parse_file(path: str) -> List[ParsedRule]:
    with open(path) as f:
        return parse_rules(f.read())