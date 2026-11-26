"""Parameter ledger: every number the simulator uses, with its confidence class.

``data/parameters.json`` tags each entry known / measured / computed /
estimated / assumed and gives its source. Modules read numbers only through
``P("group.name")``, so the assumption list in the report is the list the code
actually ran with.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")


class ParameterSet:
    def __init__(self, path=None):
        with open(path or os.path.join(DATA, "parameters.json"),
                  encoding="utf-8") as fh:
            raw = json.load(fh)
        raw.pop("meta", None)
        self._p = {"%s.%s" % (g, k): rec
                   for g, entries in raw.items() for k, rec in entries.items()}
        self._over = {}
        self.used = set()

    def __call__(self, name):
        if name not in self._p:
            raise KeyError("parameter '%s' is not in the ledger" % name)
        self.used.add(name)
        return self._over.get(name, float(self._p[name]["value"]))

    def record(self, name):
        return self._p[name]

    def override(self, name, value):
        """Perturb one entry without editing the ledger (Monte Carlo, sensitivity)."""
        self(name)
        self._over[name] = float(value)

    def reset_overrides(self):
        self._over = {}


P = ParameterSet()
