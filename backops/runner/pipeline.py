"""Backops pipeline orchestration (stages are described in AGENTS.md).

Snapshot files are materialized in the project worktree during a run, because
the existence check judges content on disk; ``run`` restores them on return.
"""

from __future__ import annotations

import difflib
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

from loguru import logger

from backops.core.execution.executor import (
    Executor,
    GroupApplyResult,
)
from backops.core.execution.existence import (
    ExistenceCheck,
    ProjectOverlay,
)
from backops.core.execution.checks import (
    CheckChain,
    CheckContext,
    build_check_chain,
)
from backops.core.languages import patch_postprocessors_for_paths
from backops.core.locator.file_remapper import FilePathRemapper
from shared.patch.checkpatch_fix import checkpatch_fix_patch
from shared.runner.timeout import check_instance_timeout
from backops.core.execution.op_dependencies import (
    build_dependency_order,
    group_by_file,
)
from backops.core.operator_adapter.agent import OperatorAdapter
from backops.core.file_adapter.agent import FileAdapter
from backops.core.operator_extraction.diff_parser import (
    PatchStructureError,
    parse_hunks,
)
from backops.core.operator_extraction.file_list import (
    PatchFileEntry,
    PatchFileList,
    build_patch_file_list,
)
from backops.core.operator_extraction.extractor import OperatorExtractor
from backops.core.models import (
    FileAdapterContext,
    FileAdapterResult,
    CodeSnapshot,
    CoverageEntry,
    FailureReason,
    StageSpan,
    PatchOutput,
    SemanticOperator,
    ValidationFeedback,
)
from backops.core.patch_resolver import (
    resolve_source_patch,
)
from backops.runner.direct_apply import (
    DirectApplyAttempt as _DirectApplyAttempt,
    apply_patch_per_file,
    check_direct_attempt,
    in_patch_order,
)
from backops.runner.final_output import (
    apply_unified_diff_to_files,
    build_patch_output,
    coverage_entries,
    operator_telemetry,
    render_unified_patch,
    unchecked_changed_files,
)
from backops.runner.group_repair import (
    execute_group,
    merge_file_adapter_result,
    mark_skipped_noop,
    recover_missing_file,
    repair_group,
    require_patch_file_entry,
    run_rewrite,
)
from backops.runner.run_state import (
    GroupTelemetry,
    NoopFileRemapper,
    PipelineInput,
    RunState,
    StageConfig,
    TargetFileProvider,
)
from backops.runner.stage_spans import compute_stage_spans, extend_stage_spans

log = logger.bind(component="Pipeline")
log_remap = logger.bind(component="Pipeline.Remap")
log_direct = logger.bind(component="DirectApply")
log_file_adapter = logger.bind(component="Pipeline.FileAdapter")


class BackopsPipeline:
    """Run the Backops backport pipeline for one instance."""

    def __init__(
        self,
        provider_config: SimpleNamespace,
        model: str,
        project_path: str | Path,
        target_file_provider: TargetFileProvider | None = None,
        source_commit: str | None = None,
        disabled_stages: set[str] | frozenset[str] | None = None,
        enable_checkpatch_fix: bool = True,
    ) -> None:
        """``disabled_stages`` controls optional pipeline stages."""
        self._model = model
        self._project_path = Path(project_path)
        self._target_file_provider = (
            target_file_provider or self._build_default_target_file_provider()
        )
        self._stages: StageConfig = StageConfig.from_disabled(disabled_stages)
        self._enable_checkpatch_fix = enable_checkpatch_fix

        self._extractor = OperatorExtractor(
            project_path=self._project_path, source_commit=source_commit
        )
        self._executor: Executor | None = None
        self._operator_adapter = OperatorAdapter(provider_config, model)
        self._file_adapter = FileAdapter(provider_config, model)
        self._file_remapper: FilePathRemapper | NoopFileRemapper = (
            FilePathRemapper(
                project_path=self._project_path,
                provider=provider_config,
                model=model,
            )
            if self._stages.file_remapper
            else NoopFileRemapper(self._project_path)
        )
        self._overlay = ProjectOverlay(self._project_path)
        self._existence_check: ExistenceCheck | None = None
        self._check_chain: CheckChain | None = None
        self._resolved_patch = ""
        self._upstream_prompt_patch = ""
        self._source_commit = source_commit
        self._ecosystem = ""
        self._commit_message = ""
        self._file_list: PatchFileList | None = None
        self._remap_log: dict[str, str] = {}

    def run(self, instance: PipelineInput) -> PatchOutput:
        """Run the pipeline for one instance and return its ``PatchOutput``.

        Worktree files materialized during the run are restored before returning.
        A patch that cannot be extracted faithfully ends as a ``structural_error``.
        """
        try:
            return self._run_impl(instance)
        except PatchStructureError as exc:
            log.error(
                "operator extraction failed for {}: {}", instance.instance_id, exc
            )
            return PatchOutput(
                unified_diff="",
                success=False,
                applied_operators=[],
                validation_errors=[
                    ValidationFeedback(
                        error_type="structural_error",
                        error_detail=f"PatchStructureError: {exc}",
                    )
                ],
                validation_error_type="structural_error",
            )
        finally:
            self._overlay.restore()

    def _remap_missing_file_paths(
        self,
        operators: list[SemanticOperator],
        source_commit: str | None = None,
    ) -> tuple[list[SemanticOperator], dict[str, str]]:
        """Remap paths absent from the target commit; unresolved edits use corresponding-file mode.

        ``create_file`` operators target new paths by design and are not remapped.

        Returns the remapped operators plus the ``{source_path: target_path}`` log —
        the coverage check needs it to attribute a source-patch file's changes to the target
        path they actually landed on.
        """
        movable = [op for op in operators if op.op_type != "create_file"]
        remapped_movable = iter(
            self._file_remapper.remap(movable, source_commit=source_commit)
        )
        remapped = [
            op if op.op_type == "create_file" else next(remapped_movable)
            for op in operators
        ]

        remap_log: dict[str, str] = {}
        for orig, updated in zip(operators, remapped):
            if orig.file_path != updated.file_path:
                remap_log[orig.file_path] = updated.file_path
        if remap_log:
            log_remap.info(
                "Remapped {} file path(s): {}",
                len(remap_log),
                remap_log,
            )

        return remapped, remap_log

    def _apply_patch_per_file(self, source_patch: str) -> _DirectApplyAttempt | None:
        return apply_patch_per_file(
            self._project_path, source_patch, load_files=self._load_target_files
        )

    def _try_direct_apply(
        self, instance: PipelineInput, source_patch: str
    ) -> _DirectApplyAttempt | None:
        """Try to apply patch directly without operator extraction.

        Args:
            instance: Pipeline input (for logging / metadata).
            source_patch: Unified diff to apply (already resolved from the
                upstream commit or the fallback patch by the caller).

        Returns:
            Direct-apply result if at least one hunk applies, or None if direct
            apply cannot help.
        """
        log_direct.debug("Attempting direct apply for {}", instance.instance_id)

        if not source_patch:
            log_direct.debug("No source patch available")
            return None

        direct_attempt = self._apply_patch_per_file(source_patch)
        if direct_attempt is None:
            log_direct.debug(
                "Patch application failed for {}",
                instance.instance_id,
            )
            return None

        if direct_attempt.success_mode == "failed":
            log_direct.debug(
                "No hunks applied for {}, falling back to operator pipeline",
                instance.instance_id,
            )
            return None

        if direct_attempt.success_mode == "partial":
            log_direct.success(
                "Partial apply succeeded for {}: applied={} failed={}",
                instance.instance_id,
                len(direct_attempt.applied_hunks),
                len(direct_attempt.failed_hunks),
            )
        return direct_attempt

    def _render_patch(
        self,
        before_files: Mapping[str, str],
        after_files: Mapping[str, str],
        file_paths: list[str],
    ) -> str:
        """Unified diff with five context lines per side; unchanged files omitted."""
        return render_unified_patch(before_files, after_files, file_paths)

    @staticmethod
    def _is_blank_or_eol_whitespace_only(before: str, after: str) -> bool:
        """True when edits touch only blank lines or trailing spaces outside ``\\`` continuations."""
        before_lines = before.splitlines()
        after_lines = after.splitlines()
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, before_lines, after_lines
        ).get_opcodes():
            if tag == "equal":
                continue
            prev_before = before_lines[i1 - 1] if i1 > 0 else ""
            prev_after = after_lines[j1 - 1] if j1 > 0 else ""
            if re.search(r"\\[ \t]*$", prev_before) or re.search(
                r"\\[ \t]*$", prev_after
            ):
                return False
            b_seg = before_lines[i1:i2]
            a_seg = after_lines[j1:j2]
            for ln in (*b_seg, *a_seg):
                if re.search(r"\\[ \t]*$", ln):
                    return False
            if all(not ln.strip(" \t") for ln in (*b_seg, *a_seg)):
                continue
            if len(b_seg) == len(a_seg) and all(
                b.rstrip(" \t") == a.rstrip(" \t") for b, a in zip(b_seg, a_seg)
            ):
                continue
            return False
        return True

    def _finalize_patch_and_files(
        self,
        base_files: Mapping[str, str],
        current_files: Mapping[str, str],
        file_paths: list[str],
    ) -> tuple[str, dict[str, str]]:
        """Render, post-process (e.g. ``c_linux`` checkpatch), re-apply, and re-check."""
        rendered_patch = self._render_patch(base_files, current_files, file_paths)
        resolved_current = dict(current_files)
        if (
            not getattr(self, "_enable_checkpatch_fix", True)
            or not rendered_patch.strip()
        ):
            return rendered_patch, resolved_current
        project_path = getattr(self, "_project_path", None)
        if project_path is None:
            return rendered_patch, resolved_current
        changed_paths = [
            path
            for path in dict.fromkeys(file_paths)
            if current_files.get(path, "") != base_files.get(path, "")
        ]
        postprocessors = patch_postprocessors_for_paths(
            changed_paths,
            ecosystem=getattr(self, "_ecosystem", ""),
            project_path=project_path,
        )
        if "checkpatch" not in postprocessors:
            return rendered_patch, resolved_current
        raw_patch = render_unified_patch(
            base_files, current_files, file_paths, normalize_rcs_id=False
        )
        fixed_patch, report = checkpatch_fix_patch(raw_patch, project_path)
        if not report.was_fixed:
            log.debug("checkpatch_fix skipped: {}", report.skipped_reason)
            return rendered_patch, resolved_current
        log.debug(
            "checkpatch_fix rewrote patch (+{} -{} lines, source={}, sha256={}) "
            "| remaining err={} warn={}",
            report.lines_added,
            report.lines_removed,
            report.script_source,
            report.script_sha256[:12],
            report.remaining_errors,
            report.remaining_warnings,
        )
        if fixed_patch == raw_patch:
            return rendered_patch, resolved_current

        reapplied = apply_unified_diff_to_files(
            base_files, fixed_patch, allowed_paths=set(changed_paths)
        )
        if reapplied is None or set(reapplied) != set(changed_paths):
            log.warning(
                "checkpatch_fix produced an inapplicable diff; keeping original verified patch"
            )
            return rendered_patch, resolved_current

        candidate_files = {**resolved_current, **reapplied}
        modified_paths = [
            path
            for path in changed_paths
            if candidate_files.get(path, "") != resolved_current.get(path, "")
        ]
        if not modified_paths:
            return rendered_patch, resolved_current

        non_trivial_paths = [
            path
            for path in modified_paths
            if not self._is_blank_or_eol_whitespace_only(
                resolved_current.get(path, ""), candidate_files.get(path, "")
            )
        ]
        check_chain = getattr(self, "_check_chain", None)
        stages = getattr(self, "_stages", None)
        chain_enabled = stages is None or stages.check_chain
        if non_trivial_paths and (not chain_enabled or check_chain is None):
            log.warning(
                "checkpatch_fix altered code tokens while check chain is unavailable; "
                "keeping original verified patch"
            )
            return rendered_patch, resolved_current

        if chain_enabled and check_chain is not None:
            unsupported = [
                path for path in non_trivial_paths if not check_chain.supports(path)
            ]
            if unsupported:
                log.warning(
                    "checkpatch_fix altered unsupported file(s) {}; "
                    "keeping original verified patch",
                    unsupported,
                )
                return rendered_patch, resolved_current

            to_check = [path for path in modified_paths if check_chain.supports(path)]
            if to_check:
                overlay = getattr(self, "_overlay", None)
                existence_check = getattr(self, "_existence_check", None)
                saved_unchecked = (
                    existence_check.unchecked_files()
                    if existence_check is not None
                    else None
                )
                overlay_payload = {
                    path: candidate_files.get(path, "") for path in changed_paths
                }
                restore_payload = {
                    path: resolved_current.get(path, "") for path in changed_paths
                }
                rejected = False
                try:
                    if overlay is not None:
                        overlay.write(overlay_payload)
                    for path in to_check:
                        violations = check_chain.violations(
                            CheckContext(
                                file_path=path,
                                base_content=base_files.get(path, ""),
                                updated_content=candidate_files.get(path, ""),
                            )
                        )
                        if violations:
                            rejected = True
                            log.warning(
                                "checkpatch_fix rewrite failed check chain on {} ({}); "
                                "keeping original verified patch",
                                path,
                                violations[0][2],
                            )
                            break
                    if (
                        not rejected
                        and non_trivial_paths
                        and existence_check is not None
                    ):
                        unchecked = existence_check.unchecked_files()
                        newly_unchecked = [
                            p for p in non_trivial_paths if p in unchecked
                        ]
                        if newly_unchecked:
                            rejected = True
                            log.warning(
                                "checkpatch_fix rewrite could not be checked on {}; "
                                "keeping original verified patch",
                                newly_unchecked,
                            )
                except Exception as exc:
                    rejected = True
                    log.warning(
                        "checkpatch_fix re-check raised {} ({}); "
                        "keeping original verified patch",
                        type(exc).__name__,
                        exc,
                    )
                finally:
                    if (
                        rejected
                        and existence_check is not None
                        and saved_unchecked is not None
                        and hasattr(existence_check, "restore_unchecked")
                    ):
                        existence_check.restore_unchecked(saved_unchecked)
                    if overlay is not None:
                        overlay.write(restore_payload if rejected else overlay_payload)
                if rejected:
                    return rendered_patch, resolved_current

        raw_verified_patch = render_unified_patch(
            base_files, candidate_files, file_paths, normalize_rcs_id=False
        )
        replayed = apply_unified_diff_to_files(
            base_files, raw_verified_patch, allowed_paths=set(changed_paths)
        )
        expected_changed = {path: candidate_files[path] for path in changed_paths}
        if replayed != expected_changed:
            log.warning(
                "checkpatch_fix re-rendered patch failed byte-exact replay; "
                "keeping original verified patch"
            )
            overlay = getattr(self, "_overlay", None)
            if overlay is not None and chain_enabled and check_chain is not None:
                overlay.write(
                    {path: resolved_current.get(path, "") for path in changed_paths}
                )
            return rendered_patch, resolved_current
        return (
            self._render_patch(base_files, candidate_files, file_paths),
            candidate_files,
        )

    def _load_target_files(self, file_paths: list[str]) -> dict[str, str]:
        """Load ``file_paths`` via the target file provider; ``KeyError`` if it omits one."""
        target_files = dict(self._target_file_provider(file_paths))
        missing = [path for path in file_paths if path not in target_files]
        if missing:
            raise KeyError(f"Target file provider omitted: {', '.join(missing)}")
        return {path: target_files[path] for path in file_paths}

    def _requested_paths(self, operators: list[SemanticOperator]) -> list[str]:
        """Deduplicated operator file paths in first-occurrence order."""
        return list(dict.fromkeys(operator.file_path for operator in operators))

    def _build_default_target_file_provider(self) -> TargetFileProvider:
        """Provider reading from ``project_path``; a missing file loads as ``""``."""

        def provider(file_paths: list[str]) -> dict[str, str]:
            contents: dict[str, str] = {}
            for file_path in file_paths:
                full = self._project_path / file_path
                if full.exists():
                    contents[file_path] = full.read_bytes().decode(
                        "utf-8", "surrogateescape"
                    )
                else:
                    log.debug(
                        "new file (not in target): {}",
                        file_path,
                    )
                    contents[file_path] = ""
            return contents

        return provider

    def _resolve_commit_message(self, source_commit: str | None) -> str:
        """Upstream commit message body — repair-agent context only."""
        if not source_commit:
            return ""
        try:
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(self._project_path),
                    "log",
                    "-1",
                    "--format=%B",
                    source_commit,
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            log.warning("commit message for {} unavailable: {}", source_commit, exc)
            return ""
        if result.returncode != 0:
            log.warning(
                "git log {} exited {}: {}",
                source_commit,
                result.returncode,
                result.stderr.strip(),
            )
            return ""
        return result.stdout.strip()

    def _run_direct_apply(
        self, instance: PipelineInput
    ) -> tuple[PatchOutput | None, _DirectApplyAttempt | None]:
        """Direct apply, validate, then check.

        Returns ``(output, None)`` for a full success, ``(None, attempt)`` for a
        partial attempt the operator pipeline continues from, else ``(None, None)``
        with the worktree back at the target content.
        """
        attempt = self._try_direct_apply(instance, self._resolved_patch)
        if attempt is None:
            return None, None
        attempt = self._check_direct_attempt(attempt)
        if attempt.success_mode == "failed":
            self._overlay.restore()
            return None, None
        if attempt.success_mode == "partial":
            return None, attempt
        log.success(
            "Direct apply succeeded for {}, skipping operator pipeline",
            instance.instance_id,
        )
        return self._direct_apply_output(attempt), None

    def _direct_apply_output(self, direct_attempt: _DirectApplyAttempt) -> PatchOutput:
        rendered_patch, final_files = self._finalize_patch_and_files(
            direct_attempt.base_files,
            direct_attempt.current_files,
            direct_attempt.touched_paths,
        )
        stage_spans = self._direct_apply_spans(direct_attempt)
        extend_stage_spans(
            stage_spans,
            "checkpatch_fix",
            base_files=direct_attempt.base_files,
            before_files=direct_attempt.current_files,
            after_files=final_files,
            paths=direct_attempt.touched_paths,
        )
        return PatchOutput(
            unified_diff=rendered_patch,
            success=True,
            applied_operators=[],
            validation_errors=[],
            direct_apply_attempted=True,
            direct_apply_succeeded=True,
            unchecked_files=self._unchecked_files(
                direct_attempt.base_files, final_files
            ),
            stage_spans=stage_spans,
        )

    @staticmethod
    def _direct_apply_spans(direct_attempt: _DirectApplyAttempt) -> list[StageSpan]:
        return compute_stage_spans(
            "direct_apply",
            base_files=direct_attempt.base_files,
            before_files=direct_attempt.base_files,
            after_files=direct_attempt.current_files,
            paths=direct_attempt.touched_paths,
        )

    def _check_direct_attempt(
        self, attempt: _DirectApplyAttempt
    ) -> _DirectApplyAttempt:
        assert self._check_chain is not None
        return check_direct_attempt(
            attempt,
            check_chain=self._check_chain,
            overlay=self._overlay,
            resolved_patch=self._resolved_patch,
        )

    def _setup_run(self, instance: PipelineInput) -> None:
        """Resolve the source patch and build this run's check infrastructure."""
        if self._stages.disabled_stages:
            log.info("disabled stages: {}", sorted(self._stages.disabled_stages))
        self._source_commit = getattr(instance, "source_commit", None)
        source_patch = getattr(instance, "source_patch", "")
        source_commit = getattr(instance, "source_commit", None)
        ecosystem = getattr(instance, "ecosystem", "")
        self._ecosystem = ecosystem
        self._resolved_patch, patch_source = resolve_source_patch(
            source_patch,
            self._project_path,
            source_commit=source_commit,
            ecosystem=ecosystem,
        )
        if self._resolved_patch:
            parse_hunks(self._resolved_patch)
        # Keep -U3 in _resolved_patch for direct_apply, while giving repair agents
        # -U8 context so adjacent sibling branches are visible without extra calls.
        if patch_source == "commit":
            self._upstream_prompt_patch, _ = resolve_source_patch(
                source_patch,
                self._project_path,
                source_commit=source_commit,
                ecosystem=ecosystem,
                context_lines=8,
            )
        else:
            self._upstream_prompt_patch = self._resolved_patch
        log.debug("resolved patch source={} for {}", patch_source, instance.instance_id)
        self._commit_message = self._resolve_commit_message(instance.source_commit)
        self._file_list = build_patch_file_list(self._resolved_patch or "")
        if self._stages.check_chain:
            self._existence_check = ExistenceCheck(
                self._project_path,
                instance.source_commit or "",
                self._resolved_patch or "",
                ecosystem,
            )
            # Pristine-tree preflight: no overlay or direct apply has run yet.
            self._existence_check.preflight(
                entry.path for entry in self._file_list.files
            )
            self._overlay.on_change = self._existence_check.invalidate
            # One chain shared by the group check, the direct-apply revoke check and
            # the final check — new check tiers plug in here, not at call sites.
            self._check_chain = build_check_chain(self._existence_check)
        else:
            self._existence_check = None
            self._overlay.on_change = None
            self._check_chain = CheckChain([])
        self._executor = Executor(
            project_path=self._project_path,
            check_chain=self._check_chain,
            source_commit=getattr(instance, "source_commit", None),
        )

    def _extract_and_order_operators(
        self,
        instance: PipelineInput,
        direct_attempt: _DirectApplyAttempt | None,
    ) -> (
        tuple[list[SemanticOperator], list[SemanticOperator], list[SemanticOperator]]
        | None
    ):
        patch_to_extract = self._resolved_patch
        if direct_attempt is not None:
            patch_to_extract = "\n".join(
                in_patch_order(
                    [*direct_attempt.failed_hunks, *direct_attempt.move_hunks],
                    self._resolved_patch,
                )
            )
            log.debug(
                "Continuing from partial direct apply for {} with {} failed hunks",
                instance.instance_id,
                len(direct_attempt.failed_hunks),
            )

        log.info("Step 2: Mine | instance={}", instance.instance_id)
        check_instance_timeout("operator extraction")
        extracted_operators = self._extractor.mine(
            patch_to_extract, instance.instance_id
        )
        if not extracted_operators:
            log.debug("no operators extracted for instance={}", instance.instance_id)
            return None

        ordered_operators = list(extracted_operators)
        if self._stages.file_remapper:
            log.info("Step 3: Remap | operators={}", len(ordered_operators))
            check_instance_timeout("remapping")
            ordered_operators, self._remap_log = self._remap_missing_file_paths(
                ordered_operators, source_commit=instance.source_commit
            )
        else:
            self._remap_log = {}

        # After remap, so files merged into one target are ordered together.
        if self._stages.dependency_order:
            log.info("Step 4: Dependency Order | operators={}", len(ordered_operators))
            ordered_operators = build_dependency_order(ordered_operators)

        unresolved_operators: list[SemanticOperator] = []
        active_operators: list[SemanticOperator] = []
        for op in ordered_operators:
            if op.op_type in (
                "create_file",
                "delete_file",
            ) or self._file_remapper.path_exists(op.file_path):
                active_operators.append(op)
            else:
                unresolved_operators.append(op)
        if unresolved_operators:
            log.warning(
                "Routing {} operator(s) on target file(s) that do not exist after remap: {}",
                len(unresolved_operators),
                sorted({op.file_path for op in unresolved_operators}),
            )
        return ordered_operators, active_operators, unresolved_operators

    def _prepare_snapshots(
        self,
        direct_attempt: _DirectApplyAttempt | None,
        active_operators: list[SemanticOperator],
    ) -> tuple[CodeSnapshot, CodeSnapshot, list[str]]:
        if direct_attempt is not None:
            initial_snapshot = CodeSnapshot(files=dict(direct_attempt.current_files))
            base_snapshot = CodeSnapshot(files=dict(direct_attempt.base_files))
            requested_paths = list(direct_attempt.touched_paths)
        else:
            initial_snapshot = None
            base_snapshot = None
            requested_paths = self._requested_paths(active_operators)

        log.info("Step 5: Load Target Files | files={}", len(requested_paths))
        if base_snapshot is None:
            base_snapshot = CodeSnapshot(
                files=dict(self._load_target_files(requested_paths))
            )
        else:
            missing = [
                path
                for path in self._requested_paths(active_operators)
                if path not in base_snapshot.files
            ]
            if missing:
                loaded = self._load_target_files(missing)
                base_snapshot.files.update(loaded)
                if initial_snapshot is not None:
                    initial_snapshot.files.update(loaded)
                requested_paths.extend(missing)
        current_snapshot = (initial_snapshot or base_snapshot).fork()
        return base_snapshot, current_snapshot, requested_paths

    def _execute_unresolved_files(
        self,
        unresolved_operators: list[SemanticOperator],
        *,
        state: RunState,
    ) -> None:
        # Handle missing target files first so existing files' imports of them resolve.
        # A file the source patch CREATES goes to FileAdapter create mode; a file the
        # source patch only MODIFIES exists somewhere else under another path —
        # creating it would be wrong, so it goes to corresponding-file mode.
        if not self._stages.file_adapter:
            state.failed_ops.extend(unresolved_operators)
            return
        for missing_ops in group_by_file(unresolved_operators):
            path = missing_ops[0].file_path
            check_instance_timeout(f"corresponding-file recovery for {path}")
            self._overlay.write(state.current_snapshot.files)
            result = self._recover_missing_file(
                path,
                missing_ops,
                telemetry=state.telemetry,
            )
            if result is None:
                state.failed_ops.extend(missing_ops)
                continue
            if result.no_corresponding_file:
                mark_skipped_noop(
                    state,
                    missing_ops,
                    range(len(missing_ops)),
                    source="file_adapter_no_corresponding_file",
                    evidence={str(op.stable_id): "agent_summary" for op in missing_ops},
                    detail=result.summary,
                )
                log_file_adapter.info(
                    "corresponding-file recovery declared absent on target for {}: {}",
                    path,
                    result.summary,
                )
                continue
            snapshot = self._merge_file_adapter_result(
                result, state.base_snapshot, state.current_snapshot
            )
            # before_files must be the pre-merge snapshot: spans taken after
            # reassigning current_snapshot compare merged with itself and stay empty.
            extend_stage_spans(
                state.stage_spans,
                "file_adapter",
                base_files=state.base_snapshot.files,
                before_files=state.current_snapshot.files,
                after_files=snapshot.files,
                paths=list(result.files),
            )
            state.current_snapshot = snapshot
            destination_path = result.target_path
            for changed_path in result.files:
                if changed_path not in state.requested_paths:
                    state.requested_paths.append(changed_path)
            if destination_path != path:
                state.diverted[path] = destination_path
            for op in missing_ops:
                state.applied_ops.append(op)
                state.resolving_stage_map[str(op.stable_id)] = "file_adapter"

    def _finalize_run(
        self,
        *,
        direct_apply_attempted: bool,
        direct_attempt: _DirectApplyAttempt | None,
        ordered_operators: list[SemanticOperator],
        active_operators: list[SemanticOperator],
        unresolved_operators: list[SemanticOperator],
        state: RunState,
    ) -> PatchOutput:
        all_operators = [*ordered_operators]
        for op in [*active_operators, *unresolved_operators]:
            if all(op.stable_id != existing.stable_id for existing in all_operators):
                all_operators.append(op)
        for op in all_operators:
            state.resolving_stage_map.setdefault(str(op.stable_id), "unresolved")
        operator_telemetry_entries = operator_telemetry(
            all_operators, state.resolving_stage_map
        )
        for file_path in state.current_snapshot.files:
            if file_path not in state.requested_paths:
                state.requested_paths.append(file_path)

        log.debug("Step 7: Render Patch | files={}", len(state.requested_paths))
        raw_patch, final_files = self._finalize_patch_and_files(
            state.base_snapshot.files,
            state.current_snapshot.files,
            state.requested_paths,
        )
        final_snapshot = CodeSnapshot(files=final_files)
        extend_stage_spans(
            state.stage_spans,
            "checkpatch_fix",
            base_files=state.base_snapshot.files,
            before_files=state.current_snapshot.files,
            after_files=final_files,
            paths=state.requested_paths,
        )

        coverage_report = self._coverage_report(
            state.base_snapshot,
            final_snapshot,
            operators=ordered_operators,
            resolving_stage_map=state.resolving_stage_map,
            direct_attempt=direct_attempt,
            diverted=state.diverted,
        )

        unchecked_files = self._unchecked_files(
            state.base_snapshot.files, final_snapshot.files
        )

        return build_patch_output(
            state=state,
            raw_patch=raw_patch,
            unchecked_files=unchecked_files,
            coverage_report=coverage_report,
            operator_telemetry=operator_telemetry_entries,
            remapper_tokens=self._file_remapper.token_usage,
            remapper_token_details=self._file_remapper.token_usage_details,
            remapper_llm_used=getattr(self._file_remapper, "llm_called", False),
            direct_apply_attempted=direct_apply_attempted,
            total_operator_count=len(ordered_operators),
        )

    def _run_impl(self, instance: PipelineInput) -> PatchOutput:
        log.debug(
            "run start: instance={} project_path={} model={}",
            instance.instance_id,
            self._project_path,
            self._model or "auto",
        )
        self._setup_run(instance)

        log.info("Step 1: Direct Apply | instance={}", instance.instance_id)
        check_instance_timeout("direct apply")
        direct_apply_attempted = bool(self._resolved_patch)
        direct_output, direct_attempt = self._run_direct_apply(instance)
        if direct_output is not None:
            return direct_output

        log.info(
            "Direct apply failed or skipped, falling back to operator pipeline for {}",
            instance.instance_id,
        )
        extracted = self._extract_and_order_operators(instance, direct_attempt)
        if extracted is None:
            return PatchOutput(
                unified_diff="",
                success=False,
                applied_operators=[],
                validation_errors=[],
                direct_apply_attempted=direct_apply_attempted,
            )
        ordered_operators, active_operators, unresolved_operators = extracted

        base_snapshot, current_snapshot, requested_paths = self._prepare_snapshots(
            direct_attempt, active_operators
        )

        log.info(
            "Step 6: Per-File Groups | grounded={} files={}",
            len(active_operators),
            len(requested_paths),
        )
        state = RunState(
            base_snapshot=base_snapshot,
            current_snapshot=current_snapshot,
            requested_paths=requested_paths,
            stage_spans=(
                self._direct_apply_spans(direct_attempt)
                if direct_attempt is not None
                else []
            ),
        )

        self._execute_unresolved_files(unresolved_operators, state=state)

        # File groups keep their first-appearance order after remap.
        groups = list(group_by_file(active_operators))
        for group_index, group_ops in enumerate(groups):
            check_instance_timeout(f"executing group {group_index + 1}/{len(groups)}")
            self._overlay.write(state.current_snapshot.files)
            self._execute_group(group_ops, state=state)

        return self._finalize_run(
            direct_apply_attempted=direct_apply_attempted,
            direct_attempt=direct_attempt,
            ordered_operators=ordered_operators,
            active_operators=active_operators,
            unresolved_operators=unresolved_operators,
            state=state,
        )

    def _execute_group(
        self,
        group_ops: list[SemanticOperator],
        *,
        state: RunState,
    ) -> None:
        """Chain-apply one file's operators, check once, repair on failure."""
        outcome = execute_group(
            group_ops,
            state=state,
            executor=self._executor,
            stages=self._stages,
            project_path=self._project_path,
        )
        if outcome is None:
            return
        ok = self._repair_group(
            outcome.remaining,
            per_op_reasons=outcome.per_op_reasons,
            file_path=outcome.file_path,
            file_content=outcome.file_content,
            merged_content=outcome.merged_content,
            execution_result=outcome.execution_result,
            state=state,
        )
        if not ok:
            failed = [
                op
                for op in outcome.remaining
                if str(op.stable_id) not in state.resolving_stage_map
            ]
            log.debug(
                "group repair exhausted on {} — {} op(s) failed",
                outcome.file_path,
                len(failed),
            )
            state.failed_ops.extend(failed)

    def _repair_group(
        self,
        operators: list[SemanticOperator],
        *,
        per_op_reasons: dict[str, list[FailureReason]],
        file_path: str,
        file_content: str | None,
        merged_content: str | None = None,
        execution_result: GroupApplyResult | None = None,
        state: RunState,
        stages: StageConfig | None = None,
        failure_context: str = "",
    ) -> bool:
        """One OperatorAdapter round re-judged by the group check, then whole-file FileAdapter.

        *stages* overrides the run's stage configuration for this repair (the
        compile gate skips the OperatorAdapter round); *failure_context*
        replaces the derived FileAdapter failure section."""
        return repair_group(
            operators,
            per_op_reasons=per_op_reasons,
            file_path=file_path,
            file_content=file_content,
            merged_content=merged_content,
            execution_result=execution_result,
            state=state,
            stages=stages or self._stages,
            operator_adapter=self._operator_adapter,
            executor=self._executor,
            file_adapter=self._file_adapter,
            existence_check=self._existence_check,
            check_chain=getattr(self, "_check_chain", None),
            project_path=self._project_path,
            resolved_patch=(
                getattr(self, "_upstream_prompt_patch", "") or self._resolved_patch
            ),
            source_commit=self._source_commit,
            commit_message=self._commit_message,
            overlay=self._overlay,
            failure_context=failure_context,
        )

    def _merge_file_adapter_result(
        self,
        result: FileAdapterResult,
        base_snapshot: CodeSnapshot,
        current_snapshot: CodeSnapshot,
    ) -> CodeSnapshot:
        """Apply a submit-gate-accepted rewrite to the snapshots."""
        return merge_file_adapter_result(
            result, self._project_path, base_snapshot, current_snapshot
        )

    def _recover_missing_file(
        self,
        file_path: str,
        operators: list[SemanticOperator],
        *,
        telemetry: GroupTelemetry,
    ) -> FileAdapterResult | None:
        """FileAdapter recovery for a path with no file in the target tree.

        A patch-created file is rebuilt from the operator details; a
        patch-modified file lives under another path, which the FileAdapter
        locates through the source patch and edits there.
        """
        return recover_missing_file(
            file_path,
            operators,
            file_list=self._file_list,
            file_remapper=self._file_remapper,
            file_adapter=self._file_adapter,
            existence_check=self._existence_check,
            check_chain=getattr(self, "_check_chain", None),
            project_path=self._project_path,
            resolved_patch=(
                getattr(self, "_upstream_prompt_patch", "") or self._resolved_patch
            ),
            source_commit=self._source_commit,
            commit_message=self._commit_message,
            telemetry=telemetry,
        )

    def _require_patch_file_entry(self, path: str) -> PatchFileEntry:
        """Require the compiled source change_kind before routing missing files."""
        return require_patch_file_entry(self._file_list, path)

    def _run_rewrite(
        self, context: FileAdapterContext, telemetry: GroupTelemetry
    ) -> FileAdapterResult:
        """One FileAdapter rewrite with the shared telemetry accounting."""
        return run_rewrite(
            self._file_adapter,
            self._existence_check,
            context,
            telemetry,
            check_chain=getattr(self, "_check_chain", None),
        )

    def _coverage_report(
        self,
        base_snapshot: CodeSnapshot,
        current_snapshot: CodeSnapshot,
        *,
        operators: list[SemanticOperator],
        resolving_stage_map: dict[str, str],
        direct_attempt: _DirectApplyAttempt | None,
        diverted: dict[str, str],
    ) -> list[CoverageEntry]:
        """Verdict every source-patch file against the final snapshot and log the summary."""
        if self._file_list is None:
            raise PatchStructureError("patch file_list has not been compiled")
        return coverage_entries(
            self._file_list,
            self._remap_log,
            base_snapshot,
            current_snapshot,
            operators=operators,
            resolving_stage_map=resolving_stage_map,
            direct_attempt=direct_attempt,
            diverted=diverted,
        )

    def _unchecked_files(
        self, base_files: Mapping[str, str], current_files: Mapping[str, str]
    ) -> list[str]:
        """Changed files with no existence check, explicitly declared."""
        return unchecked_changed_files(self._existence_check, base_files, current_files)


__all__ = ["BackopsPipeline", "PipelineInput", "TargetFileProvider"]
