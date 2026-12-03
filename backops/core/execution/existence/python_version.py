"""Select a Python major version from the unmodified target project."""

from __future__ import annotations

import ast
import configparser
import json
import os
import re
import subprocess
from pathlib import Path

from loguru import logger
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from backops.core.execution.existence.backends import CheckerError

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

log = logger.bind(component="ExistenceChecker")


def _requirement_major(requirement: str) -> int | None:
    """Use explicit major-version bounds; do not infer an exact minor version."""
    try:
        specs = SpecifierSet(requirement)
    except InvalidSpecifier:
        return None
    allowed = {2, 3}
    for spec in specs:
        try:
            version = Version(spec.version.removesuffix(".*"))
        except InvalidVersion:
            continue
        if spec.operator in ("==", "===", "~="):
            allowed.intersection_update({version.major})
        elif spec.operator == "!=" and spec.version in ("2.*", "3.*"):
            allowed.discard(version.major)
        elif spec.operator in (">=", ">") and version >= Version("3"):
            allowed.discard(2)
        elif spec.operator == "<" and version <= Version("3"):
            allowed.discard(3)
        elif spec.operator == "<=" and version < Version("3"):
            allowed.discard(3)
    return next(iter(allowed)) if len(allowed) == 1 else None


def _classifiers_major(classifiers: list[str]) -> int | None:
    versions = {
        value.split(" :: ")[2].split(".")[0]
        for value in classifiers
        if value.startswith("Programming Language :: Python :: ")
    }
    if "3" in versions:
        return 3
    if "2" in versions:
        return 2
    return None


def _setup_keywords(source: str) -> dict[str, object]:
    """Read literal setup arguments and referenced constants without executing code."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    constants: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value
    result: dict[str, object] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name != "setup":
            continue
        for keyword in node.keywords:
            if keyword.arg not in ("python_requires", "classifiers"):
                continue
            if isinstance(keyword.value, ast.Name):
                result[keyword.arg] = constants.get(keyword.value.id)
            else:
                try:
                    result[keyword.arg] = ast.literal_eval(keyword.value)
                except (ValueError, TypeError):
                    pass
    return result


def project_python_major(root: Path) -> int | None:
    """Read target declarations once, before any candidate files are overlaid.

    Prefer an explicit version, then package requirements, classifiers and
    tox (``basepython``, then ``envlist`` interpreter env names).  Missing or
    dynamic declarations leave selection to original source syntax.
    """
    version = os.environ.get("BACKOPS_TARGET_PYTHON_VERSION", "")
    if version == "2.7":
        return 2
    if version == "3" or version.startswith("3."):
        return 3

    requirements: list[tuple[str, str]] = []
    classifiers: list[str] = []
    tox_major: int | None = None
    for name in (
        "pyrightconfig.json",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "tox.ini",
    ):
        path = root / name
        if not path.is_file():
            continue
        try:
            source = path.read_text(encoding="utf-8")
            if name == "pyrightconfig.json":
                version = str(json.loads(source).get("pythonVersion", ""))
                if version == "2.7":
                    return 2
                if version == "3" or version.startswith("3."):
                    return 3
            elif name == "pyproject.toml":
                project = tomllib.loads(source).get("project", {})
                if isinstance(project.get("requires-python"), str):
                    requirements.append((name, project["requires-python"]))
                classifiers.extend(project.get("classifiers", []))
            elif name == "setup.py":
                keywords = _setup_keywords(source)
                if isinstance(keywords.get("python_requires"), str):
                    requirements.append((name, keywords["python_requires"]))
                if isinstance(keywords.get("classifiers"), (list, tuple)):
                    classifiers.extend(keywords["classifiers"])
            else:
                config = configparser.ConfigParser(interpolation=None)
                config.read_string(source)
                if name == "setup.cfg":
                    requirement = config.get("options", "python_requires", fallback="")
                    if requirement:
                        requirements.append((name, requirement))
                    classifiers.extend(
                        config.get("metadata", "classifiers", fallback="").splitlines()
                    )
                else:
                    for section in ("testenv", "testenv:py2", "testenv:py3"):
                        interpreter = config.get(
                            section, "basepython", fallback=""
                        ).strip()
                        if interpreter == "python2" or interpreter.startswith(
                            "python2."
                        ):
                            tox_major = max(tox_major or 2, 2)
                        elif interpreter == "python3" or interpreter.startswith(
                            "python3."
                        ):
                            tox_major = 3
                    if tox_major is None:
                        # Legacy envlists encode the interpreter in the env
                        # name (py26/py27/py33).  A py2 env marks a project
                        # whose code still runs on Python 2 even when a py3
                        # env is also listed for early support.
                        majors = {
                            int(match.group(1))
                            for env in _tox_env_names(
                                config.get("tox", "envlist", fallback="")
                            )
                            if (match := re.match(r"py(\d)", env))
                        }
                        if 2 in majors:
                            tox_major = 2
                        elif majors:
                            tox_major = 3
        except (OSError, UnicodeError, ValueError, configparser.Error) as exc:
            log.debug("cannot read Python version from {}: {}", path, exc)

    for name, requirement in requirements:
        major = _requirement_major(requirement)
        if major is not None:
            log.debug(
                "target Python {} selected from {} requirement {}",
                major,
                name,
                requirement,
            )
            return major
    major = _classifiers_major(classifiers)
    if major is not None:
        log.debug("target Python {} selected from package classifiers", major)
        return major
    if tox_major is not None:
        log.debug("target Python {} selected from tox.ini", tox_major)
    return tox_major


def _tox_env_names(envlist: str) -> list[str]:
    """Env names from a tox ``envlist`` value, one brace level expanded."""
    tokens: list[str] = []
    depth = 0
    token = ""
    for char in envlist:
        if char == "{":
            depth += 1
            token += char
        elif char == "}":
            depth = max(0, depth - 1)
            token += char
        elif char in ",\n" and depth == 0:
            tokens.append(token)
            token = ""
        else:
            token += char
    tokens.append(token)
    names: list[str] = []
    for name in tokens:
        name = name.strip()
        if not name:
            continue
        head, brace, tail = name.partition("{")
        if brace and tail.endswith("}"):
            names.extend(f"{head}{variant}" for variant in tail[:-1].split(","))
        else:
            names.append(name)
    return names


def resolve_python_major(
    content: str, filename: str, python2: Path | None
) -> int | None:
    """Return 2 or 3 for a compiler that accepts *content*; None when none can.

    The running Python 3 interpreter is preferred; the Python 2 compiler is
    consulted only when Python 3 rejects the source.
    """
    try:
        compile(content, filename, "exec", dont_inherit=True)
        return 3
    except SyntaxError:
        if python2 is None:
            return None

    probe = (
        "import sys\n"
        "try:\n"
        "    compile(sys.stdin.read(), sys.argv[1], 'exec')\n"
        "except SyntaxError:\n"
        "    print('syntax_error')\n"
        "else:\n"
        "    print('compiled')\n"
    )
    try:
        proc = subprocess.run(
            [str(python2), "-E", "-s", "-c", probe, filename],
            input=content.encode("utf-8"),
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckerError(
            f"cannot compile original {filename} with Python 2: {exc}"
        ) from exc
    result = proc.stdout.strip()
    if proc.returncode != 0 or result not in (b"compiled", b"syntax_error"):
        raise CheckerError(
            f"Python 2 compilation probe failed for {filename}: "
            f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
    return 2 if result == b"compiled" else 3
