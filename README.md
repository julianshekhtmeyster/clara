# CLARA

Geometric logic constraints for neural representations.

CLARA is a small research prototype for compiling symbolic rules into
projections on a model's hidden states. Instead of adding a loss term or
filtering an output, it constrains representations after every layer.

```text
rules  ->  closure  ->  geometric constraints  ->  hidden-state projection
```

For example:

```text
hospital  -> protected
protected _|_ engage
```

The prover derives `hospital _|_ engage`. The compiler turns that rule into an
orthogonality constraint, so representations for `hospital` and `engage` are
projected apart whenever they occur together.

## Rules

| Syntax | Geometric interpretation |
| --- | --- |
| `a _\|_ b` | `a` and `b` are orthogonal |
| `a <-> b` | `a` and `b` are aligned |
| `a -< b` | `a` has nonnegative dot product with `b` |
| `a -> b` | `a` lies in the span of `b` |
| `a \/ b` | representations are projected onto one alternative |
| `~a -> b` | tokens other than `a` are orthogonal to `b` |
| `c -> (a _\|_ b)` | apply a constraint when `c` is present |

Unicode equivalents are supported: `⊥`, `↔`, `≺`, `∨`, `→`, and `¬`.

## Run

```bash
python -m pip install -e ".[dev]"
python -m examples.rules
python -m examples.classifier
pytest
```

`examples/rules.py` is the smallest end-to-end example: parse, infer, compile,
and project. `examples/classifier.py` shows that a projection can be attached to
a trained toy classifier without retraining it.

## Scope

CLARA is a proof of concept, not a scalable constraint solver or a deployment
system. The examples use synthetic representations and toy tasks to demonstrate
one claim: specified representation-level relations can be made unavailable by
projection at every layer.

## Layout

```text
ar/         rule language, compiler, and geometry
provers/    symbolic closure and soft activation
model.py    minimal Transformer and projection module
examples/   focused runnable demonstrations
tests/      fast behavior tests
```
