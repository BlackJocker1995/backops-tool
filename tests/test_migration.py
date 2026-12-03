"""Standalone migration request fields consumed by source-patch resolution."""

import subprocess
from types import SimpleNamespace

import pytest

from backops import migrate_cli
from backops.core.execution.existence import CheckerError
from backops.core.models import PatchOutput
from backops.core.patch_resolver import resolve_source_patch
from backops.runner import migration
from shared.llm.client import create_tool_agent
from shared.llm.provider import DeferredProviderConfig
from shared.native_shell import SandboxUnavailable


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.mark.parametrize("with_source_commit", [True, False])
def test_migration_request_supports_source_patch_resolution(
    tmp_path, monkeypatch, with_source_commit
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    source = repo / "module.c"
    source.write_text("int value = 1;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    source.write_text("int value = 2;\n")
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_module.py").write_text("assert True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "source fix")
    commit = _git(repo, "rev-parse", "HEAD")
    patch = subprocess.check_output(
        ["git", "-C", str(repo), "show", "--format=", commit], text=True
    )
    seen = {}

    class ResolvingPipeline:
        def __init__(self, **kwargs):
            seen["worktree"] = kwargs["project_path"]

        def run(self, request):
            assert request.ecosystem == ""
            resolved, label = resolve_source_patch(
                request.source_patch,
                seen["worktree"],
                source_commit=request.source_commit,
                ecosystem=request.ecosystem,
            )
            assert label == ("commit" if with_source_commit else "yaml")
            assert "int value = 2;" in resolved
            # A standalone request must not infer Python name conventions;
            # the shared test-directory rule drops tests/ regardless of
            # ecosystem (the benchmark strips such files at verification).
            assert "tests/test_module.py" not in resolved
            return PatchOutput(
                unified_diff=resolved,
                success=True,
                applied_operators=[],
                validation_errors=[],
            )

    monkeypatch.setattr(migration, "BackopsPipeline", ResolvingPipeline)
    output = tmp_path / "generated.patch"
    result = migration.run_migration(
        repo_path=repo,
        target_ref=base,
        patch=patch,
        source_commit=commit if with_source_commit else None,
        provider_config=SimpleNamespace(),
        model="unused",
        output=output,
    )
    assert result.success
    assert output.read_text() == result.unified_diff
    assert not seen["worktree"].exists()
    assert _git(repo, "rev-parse", "HEAD") == commit
    assert not _git(repo, "status", "--porcelain")


def _repo_with_fix(tmp_path):
    """Return ``(repo, base_commit, fix_commit)`` for a one-line C change."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "demo.c").write_text("int a = 1;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "demo.c").write_text("int a = 2;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fix")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def test_migrate_parser_requires_one_source_and_defaults_to_stdout():
    parser = migrate_cli.create_parser()
    args = parser.parse_args(["migrate", "--source", "abc123"])
    assert (args.repo, args.target, args.output, args.patch) == (
        ".",
        "HEAD",
        None,
        None,
    )

    patch_args = parser.parse_args(["migrate", "--patch", "-", "-o", "out.patch"])
    assert (patch_args.source, patch_args.patch, patch_args.output) == (
        None,
        "-",
        "out.patch",
    )

    for argv in (["migrate"], ["migrate", "--source", "a", "--patch", "p.patch"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_deferred_provider_config_reads_yml_on_first_attribute_access(tmp_path):
    absent = tmp_path / "absent.yml"
    deferred = DeferredProviderConfig("openai", str(absent))
    with pytest.raises(SystemExit) as exc:
        _ = deferred.api_key
    assert exc.value.code == 1

    yml = tmp_path / "provider.yml"
    yml.write_text("openai:\n  api_key: test-key\n  model: gpt-4o\n")
    loaded = DeferredProviderConfig("openai", str(yml))
    assert (loaded.name, loaded.api_key, loaded.model) == (
        "openai",
        "test-key",
        "gpt-4o",
    )
    agent = create_tool_agent(
        provider=loaded, model="gpt-4o", system_message="s", tools=[]
    )
    assert agent.model.id == "gpt-4o"


def test_migrate_source_without_provider_yml_prints_patch_on_stdout(tmp_path, capsys):
    repo, base, fix = _repo_with_fix(tmp_path)
    migrate_cli.main(
        [
            "migrate",
            "--repo",
            str(repo),
            "--source",
            fix,
            "--target",
            base,
            "--provider-yml",
            str(tmp_path / "absent.yml"),
        ]
    )
    captured = capsys.readouterr()
    assert "-int a = 1;" in captured.out
    assert "+int a = 2;" in captured.out
    assert "Applied operators" in captured.err
    assert not (tmp_path / "workspace").exists()
    assert _git(repo, "rev-parse", "HEAD") == fix
    assert not _git(repo, "status", "--porcelain")


def test_migrate_patch_file_writes_output_file(tmp_path):
    repo, base, fix = _repo_with_fix(tmp_path)
    patch = tmp_path / "fix.patch"
    patch.write_text(
        subprocess.check_output(
            ["git", "-C", str(repo), "show", "--format=", fix], text=True
        )
    )
    out = tmp_path / "out" / "migrated.patch"
    migrate_cli.main(
        [
            "migrate",
            "--repo",
            str(repo),
            "--target",
            base,
            "--patch",
            str(patch),
            "-o",
            str(out),
        ]
    )
    assert "+int a = 2;" in out.read_text()


def test_migrate_cli_exits_1_on_unknown_source_checker_or_sandbox_failure(
    tmp_path, monkeypatch
):
    repo, _base, _fix = _repo_with_fix(tmp_path)
    monkeypatch.setattr(
        migrate_cli, "run_migration", lambda **_kw: pytest.fail("must not run")
    )
    with pytest.raises(SystemExit) as exc:
        migrate_cli.main(["migrate", "--repo", str(repo), "--source", "no-such-commit"])
    assert exc.value.code == 1

    patch = tmp_path / "p.patch"
    patch.write_text("diff --git a/demo.c b/demo.c\n")
    for failure in (
        CheckerError("existence checker 'pyright' is not installed"),
        SandboxUnavailable("Native shell isolation startup failed: Landlock ABI 3"),
    ):

        def fail(**_kw):
            raise failure

        monkeypatch.setattr(migrate_cli, "run_migration", fail)
        with pytest.raises(SystemExit) as exc:
            migrate_cli.main(["migrate", "--repo", str(repo), "--patch", str(patch)])
        assert exc.value.code == 1
