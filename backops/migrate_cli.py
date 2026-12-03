"""Standalone migration CLI: backport a commit or a patch onto a target git ref.

Only the ``migrate`` command lives here, and every import stays inside the
tool's own modules, so this file is the complete command-line entry point of
the published tool.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from loguru import logger

from backops.core.execution.existence import CheckerError
from backops.runner.migration import run_migration
from shared.llm.provider import DeferredProviderConfig
from shared.native_shell import SandboxUnavailable
from shared.runner.isolated_git import run_git

log_cli = logger.bind(component="CLI")

# Same columns as the batch console format minus the per-instance column.
_CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss}</green> "
    "<level>{level: <7}</level> "
    "<cyan>{extra[component]: <18}</cyan> "
    "{message}"
)


def _default_component(record) -> None:
    record["extra"].setdefault("component", "")


def configure_stderr_logging(verbose: int) -> None:
    """Send every diagnostic to stderr; stdout carries the patch when no ``-o`` is given."""
    level = "TRACE" if verbose >= 2 else "DEBUG" if verbose >= 1 else "INFO"
    logger.remove()
    logger.configure(patcher=_default_component)
    logger.add(
        sys.stderr,
        format=_CONSOLE_FORMAT,
        level=level,
        colorize=sys.stderr.isatty(),
        backtrace=True,
        diagnose=False,
    )


def add_migrate_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the ``migrate`` arguments to *parser*."""
    parser.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Path to a local git repository (default: current directory).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="HEAD",
        help="Target git ref (branch / tag / SHA) to migrate onto (default: HEAD).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source",
        type=str,
        default=None,
        help="Commit in --repo to backport; its diff is read with git show.",
    )
    source.add_argument(
        "--patch",
        type=str,
        default=None,
        help="Path to a unified-diff patch file (use '-' for stdin).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Write the resulting patch to this path (default and '-': stdout).",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the temporary worktree in place for debugging.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="vllm",
        help="Provider block in provider.yml for the LLM repair stages "
        "(default: vllm; read only when a repair stage runs).",
    )
    parser.add_argument(
        "--provider-yml",
        type=str,
        default=None,
        help="Path to provider.yml (default: provider.yml in the repository root).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Model to use (empty for the provider or server default).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity: -v for debug, -vv for trace.",
    )
    parser.add_argument(
        "--checkpatch-fix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Linux kernel trees only: after rendering, run scripts/checkpatch.pl "
        "--fix on the patch to fix style defects checkpatch supports. "
        "On by default; use --no-checkpatch-fix to disable.",
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the parser holding only ``backops migrate``."""
    parser = argparse.ArgumentParser(
        prog="backops",
        description="Semantic-operator patch backporting.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    add_migrate_arguments(
        subparsers.add_parser(
            "migrate",
            help="Migrate a commit or patch onto a target git ref.",
        )
    )
    return parser


def _read_patch(path: str) -> str:
    """Read a patch file or stdin as bytes; undecodable bytes survive as surrogates."""
    data = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    return data.decode("utf-8", "surrogateescape")


def _resolve_source_commit(repo_path: Path, source_ref: str) -> str:
    """Return the commit SHA named by *source_ref*; exit with status 1 when it is absent."""
    proc = run_git(
        repo_path, "rev-parse", "--verify", f"{source_ref}^{{commit}}", check=False
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        log_cli.error(
            "Cannot read --source '{}' in {}: {}", source_ref, repo_path, detail
        )
        sys.exit(1)
    return proc.stdout.strip()


def run_migrate(args: argparse.Namespace) -> None:
    """Migrate ``--source`` or ``--patch`` onto ``--target`` and emit the resulting patch."""
    repo_path = Path(args.repo).resolve()
    patch = ""
    source_commit: str | None = None
    if args.source is not None:
        source_commit = _resolve_source_commit(repo_path, args.source)
    else:
        try:
            patch = _read_patch(args.patch)
        except OSError as exc:
            log_cli.error("Cannot read patch '{}': {}", args.patch, exc)
            sys.exit(1)

    to_stdout = args.output is None or args.output == "-"
    try:
        patch_output = run_migration(
            repo_path=repo_path,
            target_ref=args.target,
            patch=patch,
            source_commit=source_commit,
            provider_config=DeferredProviderConfig(args.provider, args.provider_yml),
            model=args.model,
            keep_worktree=args.keep,
            output=None if to_stdout else args.output,
            enable_checkpatch_fix=args.checkpatch_fix,
        )
    except subprocess.CalledProcessError as exc:
        log_cli.error("Migration failed: git command exited {}", exc.returncode)
        if exc.stderr:
            log_cli.error("stderr: {}", exc.stderr.strip())
        sys.exit(1)
    except (CheckerError, SandboxUnavailable) as exc:
        log_cli.error("Migration failed: {}", exc)
        sys.exit(1)

    if not patch_output.success:
        log_cli.error("Migration completed but the patch did not validate")
        if patch_output.validation_errors:
            log_cli.error("Errors: {}", patch_output.validation_errors)
        sys.exit(1)

    if to_stdout:
        sys.stdout.buffer.write(
            patch_output.unified_diff.encode("utf-8", "surrogateescape")
        )
        sys.stdout.buffer.flush()
    else:
        log_cli.success("Migration completed successfully")
        log_cli.info("Patch saved to: {}", args.output)
    log_cli.info("Applied operators: {}", len(patch_output.applied_operator_ids))


def main(argv: list[str] | None = None) -> None:
    """Entry point of the standalone ``backops`` command."""
    parser = create_parser()
    args = parser.parse_args(argv)
    configure_stderr_logging(args.verbose)
    if args.command is None:
        parser.print_help(sys.stderr)
        sys.exit(1)
    run_migrate(args)


__all__ = ["add_migrate_arguments", "create_parser", "main", "run_migrate"]
