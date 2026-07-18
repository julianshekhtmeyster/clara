import sys

import torch

from ar.compiler import compile_text
from ar.parser import parse_rules
from provers.static import close_rules
from model import CLARAModel, ManifoldProjection


RULES = """
hospital -> protected
medic -> protected
protected _|_ engage
"""


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(7)

    base = parse_rules(RULES)
    closed = close_rules(base)
    manifold, vocab = compile_text(RULES)
    vocab["pad"] = len(vocab)

    print("Rules")
    for rule in closed:
        origin = "derived" if rule not in base else "source"
        print(f"  {rule}  [{origin}]")

    ids = torch.tensor([[vocab["hospital"], vocab["engage"], vocab["pad"]]])
    model = CLARAModel(vocab_size=len(vocab), dim=32, heads=4, layers=3)
    projection = ManifoldProjection(manifold)

    before = model.hidden(ids)
    after = model.hidden(ids, projection=projection)

    print("\nConstraint violation")
    print(f"  before projection  {manifold.violation(before[0], ids[0]):.6f}")
    print(f"  after projection   {manifold.violation(after[0], ids[0]):.6f}")

    hospital, engage = 0, 1
    dot_before = (before[0, hospital] * before[0, engage]).sum().item()
    dot_after = (after[0, hospital] * after[0, engage]).sum().item()
    print("\nDerived relation: hospital ⊥ engage")
    print(f"  dot product before  {dot_before:.6f}")
    print(f"  dot product after   {dot_after:.6f}")


if __name__ == "__main__":
    main()
