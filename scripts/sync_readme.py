#!/usr/bin/env python3
"""Sync README.md sections with actual code.

Sections between <!-- BINDING_NAME --> and <!-- /BINDING_NAME --> are
automatically regenerated from the codebase.

Usage:
    python scripts/sync_readme.py         # Update README.md
    python scripts/sync_readme.py --check # Verify README is in sync
"""

import re
import sys
import tomllib
from pathlib import Path

from api_gen import generate_api, generate_constants

ROOT = Path(__file__).parents[1]
README_PATH = ROOT / "README.md"
FEATURES_DIR = ROOT / "tests" / "features"


def generate_install() -> str:
    """Generate installation instructions."""
    return """```bash
# Install with uv (recommended): builds the C++ core and installs the dev tools
uv sync

# Alternative (pip >= 25.1)
pip install -e . --group dev

# Open the Solar System sandbox (also: python -m d3x, or examples/solar_system.py)
uv run d3x
uv run python examples/earth_moon.py --integrator leapfrog
```"""


def generate_integrators() -> str:
    """Generate integrators comparison table."""
    return """| Integrator | Type | Gravity evals / step | Best for |
|------------|------|----------------------|----------|
| `integrate(world, duration, tol)` | Adaptive DOPRI 5(4), FSAL | 6 | Default choice: accuracy to `tol`, close encounters |
| `step_dopri54(world, dt, tol)` | One adaptive step attempt | 7 | Custom stepping loops |
| `step_rk4(world, dt, steps)` | Fixed-step 4th order | 4 | Smooth orbits, fixed output cadence |
| `step_leapfrog(world, dt, steps)` | Symplectic, 2nd order | 1 | Long runs where bounded energy error matters |"""


def generate_dependencies() -> str:
    """Runtime dependencies as declared in pyproject.toml (not whatever is installed)."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return "\n".join(f"* `{dep}`" for dep in project["dependencies"])


def generate_tests() -> str:
    """Test inventory: BDD scenarios per feature and test functions per unit-test file."""
    import ast

    lines = ["| Suite | Tests | What it covers |", "|-------|------:|----------------|"]
    for path in sorted((ROOT / "tests" / "python").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        doc = (ast.get_docstring(tree) or "").splitlines()[0] if ast.get_docstring(tree) else ""
        count = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        )
        lines.append(f"| `tests/python/{path.name}` | {count} | {doc} |")
    scenarios = sum(
        len(re.findall(r"^\s*Scenario:", f.read_text(), re.MULTILINE))
        for f in FEATURES_DIR.glob("*.feature")
    )
    lines.append(
        f"| `tests/features/*.feature` (pytest-bdd) | {scenarios} | Behaviour specs in Gherkin |"
    )
    cpp = (ROOT / "tests" / "cpp" / "test_orbits.cpp").read_text().count("TEST_CASE(")
    lines.append(f"| `tests/cpp/` (doctest) | {cpp} | The C++ core without Python |")
    lines.append("")
    lines.append("Counts are test functions; parametrized cases run several times each.")
    return "\n".join(lines)


def generate_helpers() -> str:
    """Public functions and classes of the pure-Python modules, from their docstrings."""
    import ast

    modules = [
        ("d3x.orbits", ROOT / "src" / "d3x" / "orbits.py"),
        ("d3x.systems", ROOT / "src" / "d3x" / "systems.py"),
        ("d3x.viz", ROOT / "src" / "d3x" / "viz" / "__init__.py"),
        ("d3x.viz.controller", ROOT / "src" / "d3x" / "viz" / "controller.py"),
    ]
    lines = ["| Module | Name | Description |", "|--------|------|-------------|"]
    for module, path in modules:
        tree = ast.parse(path.read_text())
        exported = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
            ):
                exported = {e.value for e in node.value.elts if isinstance(e, ast.Constant)}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.ClassDef):
                continue
            if node.name.startswith("_") or (exported is not None and node.name not in exported):
                continue
            doc = (ast.get_docstring(node) or "-").strip().split("\n\n")[0].replace("\n", " ")
            kind = "class" if isinstance(node, ast.ClassDef) else "fn"
            lines.append(f"| `{module}` | {kind} `{node.name}` | {doc} |")
    return "\n".join(lines)


# Registry of binding generators
GENERATORS = {
    "CONSTANTS": generate_constants,
    "API": generate_api,
    "INSTALL": generate_install,
    "INTEGRATORS": generate_integrators,
    "DEPENDENCIES": generate_dependencies,
    "TESTS": generate_tests,
    "HELPERS": generate_helpers,
}


def sync_readme(check_only: bool = False) -> bool:
    """Sync README.md with generated content.

    Args:
        check_only: If True, don't write changes, just check if in sync.

    Returns:
        True if README is in sync (or was updated), False if out of sync.
    """
    content = README_PATH.read_text()
    original = content

    # Pattern: <!-- NAME -->\n...content...\n<!-- /NAME -->
    pattern = r"(<!-- ([A-Z_]+) -->\n)(.*?)(<!-- /\2 -->)"

    def replacer(match):
        prefix = match.group(1)
        name = match.group(2)
        suffix = match.group(4)

        if name in GENERATORS:
            new_content = GENERATORS[name]()
            return f"{prefix}{new_content}\n{suffix}"
        return match.group(0)

    content = re.sub(pattern, replacer, content, flags=re.DOTALL)

    if content == original:
        print("README.md is in sync")
        return True

    if check_only:
        print("README.md is out of sync. Run: python scripts/sync_readme.py")
        return False

    README_PATH.write_text(content)
    print("README.md updated")
    return True


if __name__ == "__main__":
    check_only = "--check" in sys.argv
    success = sync_readme(check_only)
    sys.exit(0 if success else 1)
