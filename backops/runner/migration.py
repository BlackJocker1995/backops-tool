"""Standalone patch-migration entry point, decoupled from the benchmark.

Unlike :func:`backops.runner.runner.run_instance`, this module does not read an
instance YAML, touch ``BackportInstance``, or persist batch state.  It accepts a
raw unified diff and a target git ref, builds an isolated worktree, runs the
``BackopsPipeline``, and writes the resulting patch.

``BackopsPipeline.run()`` accepts any :class:`~backops.runner.pipeline.PipelineInput`
(``instance_id``, ``source_patch``, ``source_commit``, ``ecosystem``), so a
``types.SimpleNamespace`` is sufficient and no benchmark type is needed.
Standalone migrations do not declare benchmark ecosystem test-path conventions.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

from loguru import logger

from backops.core.models import PatchOutput
from backops.runner.pipeline import BackopsPipeline
from shared.runner.worktree import instance_worktree
from shared.llm.logging import instance_agno_log

log = logger.bind(component="Migrate")


@contextmanager
def _migrate_worktree(
    repo_path: str | Path, target_ref: str, *, keep: bool = False
) -> Iterator[Path]:
    """Create a detached worktree of *repo_path* at *target_ref* and clean up.

    Thin wrapper over :func:`shared.runner.worktree.instance_worktree` that
    passes through the *keep* flag (leave the worktree in place for debugging)
    and uses the "backops-migrate-" temp prefix.
    """
    with instance_worktree(
        Path(repo_path), target_ref, prefix="backops-migrate-", keep=keep
    ) as worktree_path:
        if keep:
            log.info("keeping worktree at {}", worktree_path)
        yield worktree_path


def run_migration(
    *,
    repo_path: str | Path,
    target_ref: str,
    patch: str,
    source_commit: str | None,
    provider_config: SimpleNamespace,
    model: str,
    keep_worktree: bool = False,
    output: str | Path | None = None,
    enable_checkpatch_fix: bool = True,
) -> PatchOutput:
    """Migrate *patch* onto *target_ref* of *repo_path* via the Backops pipeline.

    Args:
        repo_path: Path to a local git repository (the source of the worktree).
        target_ref: Git ref (branch / tag / SHA) to check out in the worktree.
        patch: Raw unified-diff patch string to migrate.
        source_commit: Git ref of the source fix commit; operator extraction grows context
            against its parent.  ``None`` caps context at 3 context lines.
        provider_config: LLM provider settings (``url``, ``api_key``, ...).
        model: Model identifier forwarded to LLM-backed agents.
        keep_worktree: If true, leave the worktree in place after running.
        output: File path for the resulting patch.  ``None`` (the default) and
            ``"-"`` write no file; the caller reads ``PatchOutput.unified_diff``.

    Returns:
        The :class:`PatchOutput` produced by the pipeline.
    """
    repo_path = Path(repo_path)
    instance_id = f"migrate-{repo_path.name}-{target_ref[:8]}"
    out_path = Path(output) if output and str(output) != "-" else None
    agno_log = instance_agno_log(out_path) if out_path is not None else nullcontext()

    with (
        agno_log,
        _migrate_worktree(repo_path, target_ref, keep=keep_worktree) as worktree,
    ):
        request = SimpleNamespace(
            instance_id=instance_id,
            source_patch=patch,
            source_commit=source_commit,
            ecosystem="",  # No benchmark ecosystem test-path conventions.
        )
        pipeline = BackopsPipeline(
            provider_config=provider_config,
            model=model,
            project_path=worktree,
            source_commit=source_commit,
            enable_checkpatch_fix=enable_checkpatch_fix,
        )
        patch_output = pipeline.run(request)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(
            patch_output.unified_diff.encode("utf-8", "surrogateescape")
        )
        log.info("patch written to {}", out_path)
    return patch_output


__all__ = ["run_migration", "_migrate_worktree"]
