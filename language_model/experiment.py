"""Compatibility entry point for the WikiText experiment."""
import importlib
import sys

_implementation = importlib.import_module("language_model.wiki_text.experiment")
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
