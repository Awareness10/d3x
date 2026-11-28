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


def generate_features() -> str:
    """Generate feature summary from Gherkin files."""
    lines = ["| Feature | Scenarios | Description |", "|---------|-----------|-------------|"]

    feature_info = [
        ("world.feature", "World Container", "Body management, SoA arrays, zero-copy numpy"),
        ("gravity.feature", "Gravity", "Inverse-square law, Newton's 3rd, superposition"),
        ("integrators.feature", "Integrators", "RK4, DOPRI54 adaptive, leapfrog symplectic"),
        ("conservation.feature", "Conservation", "Energy, angular momentum, integrator comparison"),
    ]

    for filename, name, desc in feature_info:
        path = FEATURES_DIR / filename
        if path.exists():
            content = path.read_text()
            scenario_count = len(re.findall(r"^\s*Scenario:", content, re.MULTILINE))
            lines.append(f"| {name} | {scenario_count} | {desc} |")

    return "\n".join(lines)


def generate_install() -> str:
    """Generate installation instructions."""
    return """```bash
# Install with uv (recommended): builds the C++ core and installs the dev tools
uv sync

# Alternative (pip >= 25.1)
pip install -e . --group dev

# Run the visualization examples
uv run python examples/solar_system.py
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


# Registry of binding generators
GENERATORS = {
    "CONSTANTS": generate_constants,
    "API": generate_api,
    "FEATURES": generate_features,
    "INSTALL": generate_install,
    "INTEGRATORS": generate_integrators,
    "DEPENDENCIES": generate_dependencies,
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
