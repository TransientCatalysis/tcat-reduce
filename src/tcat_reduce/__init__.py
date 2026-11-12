"""tcat-reduce -- reduce a mechanism to the parameters its data can support.

Implements the declared tool `tcat-reduce` under the `limit-ladder` method.
Three modules carry the science and know nothing about artifacts or the SDK:

    network.py   the editing layer: rewrite a model-spec's step network under a
                 limit (equilibrate a step, merge or lump two through a
                 quasi-steady intermediate, take a species to vanishing
                 coverage), with sympy deriving the closed form a reader sees
    propose.py   which limits the data is blind to, by each move's own
                 direction sensitivity
    score.py     what each candidate costs on the same data, whether the
                 F-form gate accepts it, and whether the parent can reach it
                 inside its physical bounds

`cli.py` is the conforming shell.
"""

__version__ = "0.2.0"
