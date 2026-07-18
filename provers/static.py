# clara/provers/static.py

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ar.parser import ParsedRule, RType

@dataclass
class ProvenanceRule:
    rule:    ParsedRule
    derived: bool                   = False
    parents: Tuple[ParsedRule, ...] = field(default_factory=tuple)

    def why(self) -> str:
        if not self.derived:
            return f"{self.rule}  [base]"
        p1, p2 = self.parents
        return f"{self.rule}  [from: ({p1})  +  ({p2})]"

def _apply_pair(r1: ParsedRule, r2: ParsedRule) -> Optional[ParsedRule]:
    if r1.rtype == RType.PRECEDE and r2.rtype == RType.PRECEDE:
        if r1.tgt == r2.src and r1.src != r2.tgt:
            return ParsedRule(RType.PRECEDE, r1.src, r2.tgt)

    if r1.rtype == RType.IMPLY:
        A, B = r1.src, r1.tgt
        r2t, r2s, r2g = r2.rtype, r2.src, r2.tgt

        if r2t == RType.IMPLY   and r2s == B and A != r2g: return ParsedRule(RType.IMPLY,   A,   r2g)
        if r2t == RType.PERP    and r2s == B and A != r2g: return ParsedRule(RType.PERP,    A,   r2g)
        if r2t == RType.PERP    and r2g == B and A != r2s: return ParsedRule(RType.PERP,    r2s, A)
        if r2t == RType.ALIGN   and r2s == B and A != r2g: return ParsedRule(RType.ALIGN,   A,   r2g)
        if r2t == RType.ALIGN   and r2g == B and A != r2s: return ParsedRule(RType.ALIGN,   r2s, A)
        if r2t == RType.PRECEDE and r2s == B and A != r2g: return ParsedRule(RType.PRECEDE, A,   r2g)
        if r2t == RType.EITHER  and r2s == B and A != r2g: return ParsedRule(RType.EITHER,  A,   r2g)
        if r2t == RType.EITHER  and r2g == B and A != r2s: return ParsedRule(RType.EITHER,  r2s, A)
        if r2t == RType.NEGATE  and r2s == B and A != r2g: return ParsedRule(RType.NEGATE,  A,   r2g)

        if r2t == RType.WHEN and r2s == B and A != r2g:
            return ParsedRule(RType.WHEN, A, r2g, condition=r2.condition, inner=r2.inner)
        if r2t == RType.WHEN and r2.condition == B:
            return ParsedRule(RType.WHEN, r2s, r2g, condition=A, inner=r2.inner)

    if r1.rtype == RType.NEGATE and r2.rtype == RType.IMPLY:
        A, B = r1.src, r1.tgt
        if r2.src == B and A != r2.tgt:
            return ParsedRule(RType.NEGATE, A, r2.tgt)

    return None

def close(rules: List[ParsedRule]) -> List[ProvenanceRule]:
    prov   = {r: ProvenanceRule(rule=r) for r in rules}
    active = set(prov.keys())

    while True:
        new_rules = set()
        rule_list = list(active)
        for r1 in rule_list:
            for r2 in rule_list:
                for left, right in [(r1, r2), (r2, r1)]:
                    derived = _apply_pair(left, right)
                    if derived and derived not in prov:
                        new_rules.add((derived, left, right))
        if not new_rules:
            break
        for derived, p1, p2 in new_rules:
            if derived not in prov:
                prov[derived] = ProvenanceRule(rule=derived, derived=True, parents=(p1, p2))
                active.add(derived)

    return list(prov.values())

def close_rules(rules: List[ParsedRule]) -> List[ParsedRule]:
    return [p.rule for p in close(rules)]

def explain(rules: List[ParsedRule]) -> str:
    provenance = close(rules)
    base    = [p for p in provenance if not p.derived]
    derived = [p for p in provenance if p.derived]
    lines   = ["Base rules:"] + [f"  {p.rule}" for p in base]
    lines  += [f"\nDerived rules ({len(derived)}):"] + [f"  {p.why()}" for p in derived]
    return "\n".join(lines)