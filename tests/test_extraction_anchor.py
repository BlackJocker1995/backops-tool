"""Extraction-time line-range anchor tests.

String-diff tests verify the frozen anchor region lines derived from the hunk
structure.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backops.core.operator_extraction.operator_builder import build_operators


def _diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _mine(diff: str, reader=None):
    return build_operators(diff, instance_id="t", source_file_reader=reader)


def _line_of(source: str, marker: str) -> int:
    """1-based line number of the (unique) line containing *marker*."""
    hits = [i for i, line in enumerate(source.splitlines(), 1) if marker in line]
    assert len(hits) == 1, f"marker {marker!r} must be unique: {hits}"
    return hits[0]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )


# ``host = self._get_raw_host()`` appears twice (get_host and get_port) so
# context growth cannot stop at one pre line; the blank line between the
# pre-context and the change stays outside the context — the seam.
SOURCE = (
    "import settings\n"
    "from things import split_domain_port, validate_host\n"
    "\n"
    "\n"
    "class HttpRequest(object):\n"
    "    def get_host(self):\n"
    "        host = self._get_raw_host()\n"
    "\n"
    "        # There is no hostname validation when DEBUG=True\n"
    "        if settings.DEBUG:\n"
    "            return host\n"
    "\n"
    "        domain, port = split_domain_port(host)\n"
    "        if domain and validate_host(domain, settings.ALLOWED_HOSTS):\n"
    "            return host\n"
    "        else:\n"
    "            raise DisallowedHost(msg)\n"
    "\n"
    "    def get_port(self):\n"
    "        host = self._get_raw_host()\n"
    "        return 80\n"
)

_SINGLE_GROUP_DIFF = _diff(
    "--- a/base.py",
    "+++ b/base.py",
    "@@ -6,8 +6,9 @@",
    "     def get_host(self):",
    "         host = self._get_raw_host()",
    " ",
    "-        # There is no hostname validation when DEBUG=True",
    "-        if settings.DEBUG:",
    "-            return host",
    "+        # Allow localhost variants when DEBUG is on",
    "+        allowed_hosts = settings.ALLOWED_HOSTS",
    "+        if settings.DEBUG and not allowed_hosts:",
    "+            allowed_hosts = ['localhost']",
    " ",
    "         domain, port = split_domain_port(host)",
)

_TWO_GROUP_DIFF = _diff(
    "--- a/base.py",
    "+++ b/base.py",
    "@@ -6,11 +6,12 @@",
    "     def get_host(self):",
    "         host = self._get_raw_host()",
    " ",
    "-        # There is no hostname validation when DEBUG=True",
    "-        if settings.DEBUG:",
    "-            return host",
    "+        # Allow localhost variants when DEBUG is on",
    "+        allowed_hosts = settings.ALLOWED_HOSTS",
    "+        if settings.DEBUG and not allowed_hosts:",
    "+            allowed_hosts = ['localhost']",
    " ",
    "         domain, port = split_domain_port(host)",
    "-        if domain and validate_host(domain, settings.ALLOWED_HOSTS):",
    "+        if domain and validate_host(domain, allowed_hosts):",
    "             return host",
    "         else:",
)


def _reader(path: str) -> str | None:
    return SOURCE if path == "base.py" else None


class TestSegmentAnchor:
    def test_replace_anchor_fields(self) -> None:
        ops = _mine(_SINGLE_GROUP_DIFF, _reader)
        assert len(ops) == 1
        op = ops[0]
        assert op.op_type == "replace"
        assert op.anchor is not None
        anchor = op.anchor
        # Region lines derive from the hunk structure, not text matching.
        assert anchor.old_line_start == _line_of(
            SOURCE, "# There is no hostname validation"
        )
        # The three deleted lines: comment, if, return.
        assert (
            anchor.old_line_end
            == _line_of(SOURCE, "# There is no hostname validation") + 2
        )

    def test_insert_anchor_marks_insertion_line(self) -> None:
        source = "def one():\n    return 1\n\n\ndef two():\n    return 2\n"
        diff = _diff(
            "--- a/base.py",
            "+++ b/base.py",
            "@@ -4,3 +4,5 @@",
            " ",
            " def two():",
            "+    print('start')",
            "+    print('end')",
            "     return 2",
        )
        ops = _mine(diff, lambda path: source if path == "base.py" else None)
        assert len(ops) == 1
        op = ops[0]
        assert op.op_type == "insert"
        assert op.anchor is not None
        assert op.anchor.old_line_start == _line_of(source, "return 2")
        assert op.anchor.old_line_end == op.anchor.old_line_start

    def test_eof_append_anchor_line_after_last_source_line(self) -> None:
        source = "def one():\n    return 1\n\n\ndef two():\n    return 2\n"
        diff = _diff(
            "--- a/base.py",
            "+++ b/base.py",
            "@@ -5,2 +5,5 @@",
            " def two():",
            "     return 2",
            "+",
            "+def three():",
            "+    return 3",
        )
        ops = _mine(diff, lambda path: source if path == "base.py" else None)
        assert len(ops) == 1
        anchor = ops[0].anchor
        assert anchor is not None
        assert anchor.old_line_start == 7  # after "    return 2" (line 6)
        assert anchor.old_line_end == 7

    def test_welded_anchor_covers_union_region(self) -> None:
        ops = _mine(_TWO_GROUP_DIFF, _reader)
        assert len(ops) == 1, "the two groups must weld into one operator"
        op = ops[0]
        assert op.op_type == "replace"
        assert op.anchor is not None
        assert op.anchor.old_line_start == _line_of(
            SOURCE, "# There is no hostname validation"
        )
        assert op.anchor.old_line_end == _line_of(SOURCE, "ALLOWED_HOSTS):")
        # The shared context between the groups is inside the region.
        assert len(op.text.old_code.splitlines()) == (
            op.anchor.old_line_end - op.anchor.old_line_start + 1
        )

    def test_no_reader_leaves_anchor_absent(self) -> None:
        ops = _mine(_SINGLE_GROUP_DIFF, None)
        assert len(ops) == 1
        assert ops[0].anchor is None

    def test_lifecycle_operator_has_no_anchor(self) -> None:
        diff = _diff(
            "--- /dev/null",
            "+++ b/new_file.py",
            "@@ -0,0 +1,2 @@",
            "+def fresh():",
            "+    return 0",
        )
        ops = _mine(diff, _reader)
        assert len(ops) == 1
        assert ops[0].op_type == "create_file"
        assert ops[0].anchor is None


# Target drift: a docstring line sits between the def line and the host line,
# so the operator's two-line pre-context run does not occur; the anchor lines
# (host line, domain line) and the old block itself are present verbatim.
TARGET = (
    "import settings\n"
    "from things import split_domain_port, validate_host\n"
    "\n"
    "\n"
    "class HttpRequest(object):\n"
    "    def get_host(self):\n"
    '        """Return the HTTP host."""\n'
    "        host = self._get_raw_host()\n"
    "\n"
    "        # There is no hostname validation when DEBUG=True\n"
    "        if settings.DEBUG:\n"
    "            return host\n"
    "\n"
    "        domain, port = split_domain_port(host)\n"
    "        if domain and validate_host(domain, settings.ALLOWED_HOSTS):\n"
    "            return host\n"
    "        else:\n"
    "            raise DisallowedHost(msg)\n"
    "\n"
    "    def get_port(self):\n"
    "        host = self._get_raw_host()\n"
    "        return 80\n"
)


@pytest.fixture()
def repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "base.py").write_text(SOURCE, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "base.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, fix
