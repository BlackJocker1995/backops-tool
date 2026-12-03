"""Deterministic missing-path retrieval followed by constrained adjudication."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from time import perf_counter
from types import SimpleNamespace

from loguru import logger

from backops.core.agents.base import RecoveryAgent
from backops.core.locator.path_resolver import (
    RetrievalResult,
    resolve_target_path,
    retrieve_candidates,
)
from backops.core.locator.prompts import (
    REMAPPER_SYSTEM_PROMPT,
    build_file_remapper_user_prompt,
)
from backops.core.locator.toolkit import TOOL_CALL_LIMIT, RemapToolkit
from backops.core.models import SemanticOperator

log = logger.bind(component="Pipeline.Remap")

_IMPORT_LINE_RE = re.compile(
    r"^\s*(?:import|from\s+\S+\s+import|#\s*include\b|.*?\brequire\s*\()"
)
_RELATIVE_PY_IMPORT_RE = re.compile(r"^\s*from\s+(\.+)([A-Za-z0-9_.]*)\s+import\b")


def _module_reference_patterns(missing_path: str) -> tuple[list[str], str]:
    """Return exact module/path reference tokens and stem for a missing path."""
    posix = PurePosixPath(missing_path)
    stem = posix.stem
    no_ext = str(posix.with_suffix("")) if posix.suffix else str(posix)
    tokens: list[str] = []
    if posix.suffix == ".py":
        dotted = no_ext.replace("/", ".")
        if dotted.endswith(".__init__"):
            dotted = dotted[: -len(".__init__")]
        if dotted:
            tokens.append(dotted)
    elif posix.suffix == ".java":
        dotted = no_ext.replace("/", ".")
        if "/" in no_ext:
            # Strip common source roots like src/main/java/
            parts = no_ext.split("/")
            for idx in range(len(parts)):
                if parts[idx] in {"java", "src"} and idx + 1 < len(parts):
                    tokens.append(".".join(parts[idx + 1 :]))
        tokens.append(dotted)
    else:
        tokens.append(missing_path)
        if no_ext != missing_path:
            tokens.append(no_ext)
    return list(dict.fromkeys(tokens)), stem


def _resolves_relative_py_import(
    caller_path: str, missing_path: str, line: str, missing_dotted: list[str], stem: str
) -> bool:
    """Return True if a Python relative ``from ..mod import ...`` targets missing_path."""
    if not missing_path.endswith(".py"):
        return False
    match = _RELATIVE_PY_IMPORT_RE.match(line)
    if not match:
        return False
    dots, submod = match.groups()
    base = PurePosixPath(caller_path).parent
    for _ in range(len(dots) - 1):
        if base == PurePosixPath("."):
            return False
        base = base.parent
    base_dotted = "" if base == PurePosixPath(".") else str(base).replace("/", ".")
    if submod:
        resolved = f"{base_dotted}.{submod}" if base_dotted else submod
        return resolved in missing_dotted
    return (
        PurePosixPath(missing_path).parent == base
        and bool(stem)
        and bool(re.search(rf"\b{re.escape(stem)}\b", line))
    )


def _line_references_missing_path(
    caller_path: str,
    missing_path: str,
    line: str,
    tokens: list[str],
    stem: str,
    parent_dotted: str,
) -> bool:
    """Return True when one code line imports, includes, or qualifies missing_path."""
    is_import = bool(_IMPORT_LINE_RE.match(line))
    for tok in tokens:
        if not tok:
            continue
        is_qualified = "." in tok or "/" in tok
        if (is_import or is_qualified) and re.search(
            rf"(?<![\w./]){re.escape(tok)}(?!\w)", line
        ):
            return True
    if _resolves_relative_py_import(caller_path, missing_path, line, tokens, stem):
        return True
    if is_import and stem:
        same_dir = (
            PurePosixPath(caller_path).parent == PurePosixPath(missing_path).parent
        )
        if same_dir and re.search(rf"\b{re.escape(stem)}\b", line):
            return True
        if (
            missing_path.endswith(".py")
            and parent_dotted
            and parent_dotted != "."
            and f"from {parent_dotted} import" in line
            and re.search(rf"\b{re.escape(stem)}\b", line)
        ):
            return True
    return False


def _find_cross_file_references(
    missing_path: str, all_operators: list[SemanticOperator]
) -> list[dict[str, str]]:
    """Find imports or includes in other patch operators targeting missing_path."""
    tokens, stem = _module_reference_patterns(missing_path)
    missing_parent = PurePosixPath(missing_path).parent
    parent_dotted = str(missing_parent).replace("/", ".")
    refs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for op in all_operators:
        if op.file_path == missing_path:
            continue
        code = op.text.new_code or ""
        if not code:
            continue
        for line in code.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _line_references_missing_path(
                op.file_path, missing_path, stripped, tokens, stem, parent_dotted
            ):
                key = (op.file_path, stripped)
                if key not in seen:
                    seen.add(key)
                    refs.append({"file_path": op.file_path, "line": stripped})
    return refs


class FilePathRemapper(RecoveryAgent):
    """Keep deterministic mappings; adjudicate only within ranked candidate evidence."""

    def __init__(
        self, project_path: Path, provider: SimpleNamespace, model: str
    ) -> None:
        super().__init__(provider, model)
        self._project_path = Path(project_path)
        self._target_commit: str | None = None
        self._paths: frozenset[str] = frozenset()
        self._findings: dict[str, dict[str, object]] = {}

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self._project_path), *args],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=30,
        ).stdout

    def _capture_target(self) -> None:
        self._target_commit = self._git(
            "rev-parse", "--verify", "HEAD^{commit}"
        ).strip()
        tree = self._git("ls-tree", "-r", "-z", self._target_commit)
        self._paths = frozenset(
            record.split("\t", 1)[1]
            for record in tree.split("\0")
            if record and record.split("\t", 1)[0].split()[1] == "blob"
        )

    def locator_findings(self, missing_path: str) -> str | None:
        """Candidate/code evidence, limitations, reads and decision for FileAdapter."""
        record = self._findings.get(missing_path)
        return json.dumps(record, ensure_ascii=False) if record is not None else None

    def decision_status(self, missing_path: str) -> str | None:
        """Return the final remap status ('resolved', 'create', 'unresolved') if recorded."""
        record = self._findings.get(missing_path)
        if record is None:
            return None
        status = record.get("status")
        return str(status) if status is not None else None

    def path_exists(self, path: str) -> bool:
        """Target membership never consults mutable disk or index contents."""
        if self._target_commit is None:
            self._capture_target()
        return path in self._paths

    def remap(
        self, operators: list[SemanticOperator], source_commit: str | None = None
    ) -> list[SemanticOperator]:
        """Remap operators; source_commit is the upstream PATCH commit."""
        self.reset_token_usage()
        self._findings = {}
        if not operators:
            return operators
        self._capture_target()
        assert self._target_commit is not None
        missing: dict[str, list[SemanticOperator]] = {}
        for op in operators:
            if op.op_type != "create_file" and not self.path_exists(op.file_path):
                missing.setdefault(op.file_path, []).append(op)
        # Resolve symbolic refs once; every source read uses the same pre-image.
        source_ref = (
            self._git("rev-parse", "--verify", f"{source_commit}^1").strip()
            if source_commit is not None and missing
            else None
        )
        mapping: dict[str, str] = {}
        all_target_files = sorted(self._paths)
        for path, path_ops in missing.items():
            started = perf_counter()
            deterministic = resolve_target_path(
                self._project_path,
                self._target_commit,
                path,
                all_target_files=all_target_files,
                source_commit=source_ref,
            )
            log.info(
                "remap deterministic | path={} resolved={} elapsed_s={:.6f}",
                path,
                deterministic,
                perf_counter() - started,
            )
            if deterministic is not None:
                mapping[path] = deterministic
                self._findings[path] = {
                    "status": "resolved",
                    "deterministic_resolution": deterministic,
                    "reason": "existing deterministic path rule",
                }
                continue
            retrieval = retrieve_candidates(
                self._project_path,
                self._target_commit,
                path,
                source_ref=source_ref,
                operators=path_ops,
                all_target_files=all_target_files,
            )
            record: dict[str, object] = {"retrieval": retrieval.summary()}
            self._findings[path] = record
            cross_refs = _find_cross_file_references(path, operators)
            if cross_refs:
                record["cross_file_references"] = cross_refs
            if not retrieval.candidates:
                if retrieval.complete and cross_refs:
                    record.update(
                        status="create",
                        reason=(
                            "No matching target candidates in complete retrieval; "
                            "other patch files import or reference this missing path."
                        ),
                    )
                    log.info(
                        "remap deterministic create | path={} refs={}",
                        path,
                        len(cross_refs),
                    )
                else:
                    record.update(
                        status="unresolved",
                        retrieval_status=retrieval.status,
                        reason="No verified candidates; unknown outside retrieval scope, not repository-wide absence.",
                    )
                continue
            mapped = self._remap_single_path(
                retrieval, path_ops, record, cross_file_references=cross_refs
            )
            if mapped is not None:
                mapping[path] = mapped
        return [
            op.model_copy(update={"file_path": mapping[op.file_path]})
            if op.op_type != "create_file" and op.file_path in mapping
            else op
            for op in operators
        ]

    def _remap_single_path(
        self,
        retrieval: RetrievalResult,
        operators: list[SemanticOperator],
        record: dict[str, object],
        *,
        cross_file_references: list[dict[str, str]] | None = None,
    ) -> str | None:
        tools = RemapToolkit(retrieval)
        started = perf_counter()
        usage_before = self.token_usage_details.to_dict()
        outcome = None
        failure_reason = ""
        try:
            outcome = self._invoke_agent(
                system_message=REMAPPER_SYSTEM_PROMPT,
                toolkit=tools,
                prompt=build_file_remapper_user_prompt(
                    retrieval=retrieval,
                    operators=operators,
                    cross_file_references=cross_file_references,
                ),
                completion=lambda: tools.terminal_output,
                tool_call_limit=TOOL_CALL_LIMIT,
            )
        except Exception as exc:
            failure_reason = f"agent_error:{type(exc).__name__}"
            raise
        finally:
            elapsed = perf_counter() - started
            usage_after = self.token_usage_details.to_dict()
            usage = {
                key: value - usage_before[key]
                if value is not None and usage_before[key] is not None
                else None
                for key, value in usage_after.items()
            }
            decision = tools.decision or {
                "status": "unresolved",
                "reason": failure_reason
                or (
                    "tool_call_budget_exhausted"
                    if outcome is None
                    else "no_valid_submission"
                ),
            }
            record.update(
                decision=decision,
                status=decision["status"],
                calls=tools.call_journal,
                adjudication_seconds=elapsed,
                tool_seconds=tools.tool_seconds,
                non_tool_seconds=max(0.0, elapsed - tools.tool_seconds),
                token_usage=usage,
            )
            log.info(
                "remap adjudication | path={} status={} reason={} elapsed_s={:.6f} "
                "tool_s={:.6f} non_tool_s={:.6f} calls={} usage={}",
                retrieval.source_path,
                decision["status"],
                decision["reason"],
                elapsed,
                tools.tool_seconds,
                max(0.0, elapsed - tools.tool_seconds),
                tools.tool_calls,
                usage,
            )
        if tools.decision is not None and tools.decision["status"] == "resolved":
            return str(tools.decision["path"])
        return None
