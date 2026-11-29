"""Command line.

    python ask.py build                  # build the index once
    python ask.py "your question"        # answer one question, print the JSON
"""
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
if sys.argv[1] == "build":
    from raapid.index import build

    build()
else:
    from raapid.pipeline import Service

    print(Service().answer(" ".join(sys.argv[1:])).model_dump_json(indent=2))
