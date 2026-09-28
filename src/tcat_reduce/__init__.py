"""tcat-reduce -- reduce a mechanism to the parameters its data can support.

Implements the declared tool `tcat-reduce` under the `limit-ladder` method.
Three modules carry the science and know nothing about artifacts or the SDK:

    network.py   the editing layer: rewrite a model-spec's step network under a
                 limit (quasi-equilibrate a step, make it irreversible, merge two
                 steps through a quasi-steady intermediate), with sympy deriving
                 the closed form a reader sees
    propose.py   which limits a fit's uncertainty evidence suggests
    score.py     what each candidate costs on the same data, and whether the
                 F-form likelihood-ratio gate accepts it

`cli.py` is the conforming shell.
"""

__version__ = "0.1.0"
