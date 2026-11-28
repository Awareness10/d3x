"""README drift: generated sections, code snippets, links, documented keys and commands.

`scripts/sync_readme.py --check` covers the generated sections; these tests cover the
hand-written parts, which nothing else would notice going stale.
"""

import importlib.util
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
README = (ROOT / "README.md").read_text()


def code_blocks(language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", README, re.S)


def test_generated_sections_are_in_sync(capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import sync_readme

        assert sync_readme.sync_readme(check_only=True), "run: python scripts/sync_readme.py"
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _have_headless_gl() -> bool:
    try:
        import moderngl

        moderngl.create_context(standalone=True, backend="egl").release()
        return True
    except Exception:
        return False


def test_python_snippets_run(tmp_path, monkeypatch):
    """Every narrative Python block runs, in order, in one namespace (as a reader would)."""
    blocks = [b for b in code_blocks("python") if "from d3x import (" not in b]  # API list
    assert len(blocks) >= 3
    if not _have_headless_gl():
        blocks = [b for b in blocks if "OffscreenViewer" not in b]
    monkeypatch.chdir(tmp_path)  # snippets that save files write here
    exec(compile("\n".join(blocks), "README.md", "exec"), {})


def test_local_links_and_images_exist():
    targets = re.findall(r'(?:src|srcset|href)="([^"]+)"', README)
    targets += re.findall(r"\]\(([^)\s]+)\)", README)
    local = [t for t in targets if not t.startswith(("http://", "https://", "#", "mailto:"))]
    assert local, "expected some local links (logo, screenshots, AGENTS.md)"
    missing = [t for t in local if not (ROOT / t).exists()]
    assert not missing, f"README links to missing files: {missing}"


def _slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, drop punctuation, spaces to dashes."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def test_anchor_links_point_at_headings():
    anchors = {_slug(h) for h in re.findall(r"^#{2,4} (.+)$", README, re.M)}
    links = re.findall(r'href="#([^"]+)"', README) + re.findall(r"\]\(#([^)]+)\)", README)
    assert links
    broken = [link for link in links if link not in anchors]
    assert not broken, f"anchors without a heading: {broken}"


def test_documented_keys_exist_in_the_viewer():
    from d3x.viz import CONTROLS

    table = README[README.index("| Key | Action") :].split("\n\n")[0]
    keys = {k for k in re.findall(r"`([^`]+)`", table)}
    assert {"Space", "F5", "M"} <= keys
    missing = [k for k in keys if k not in CONTROLS]
    assert not missing, f"README documents keys the viewer does not list: {missing}"


def test_example_commands_parse():
    """`uv run python examples/x.py --flags` lines use flags the examples accept."""
    commands = [
        line.split("#")[0].strip()
        for block in code_blocks("bash")
        for line in block.splitlines()
        if line.strip().startswith("uv run python examples/")
    ]
    assert commands
    for command in commands:
        argv = shlex.split(command)[3:]  # drop "uv run python"
        path = ROOT / argv[0]
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = sys.argv
        sys.argv = argv
        try:
            module.parse_args()
        except SystemExit as exc:
            pytest.fail(f"{command!r} has invalid arguments ({exc})")
        finally:
            sys.argv = old
