"""Run the D3X Solar System sandbox from a checkout: ``uv run python main.py --help``.

The same as the installed ``d3x`` command and ``python -m d3x``; the code is in d3x/cli.py.
"""

from d3x.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
