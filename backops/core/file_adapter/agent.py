"""File rewrite agent: whole-file repair through one isolated Bash tool and static
submission checks."""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from backops.core.file_adapter.tools import FileAdapterToolkit
from backops.core.file_adapter.prompts import (
    FILE_ADAPTER_SYSTEM_PROMPT,
    build_file_adapter_user_prompt,
)
from backops.core.execution.checks import CheckChain
from backops.core.execution.existence import CheckerError, ExistenceCheck
from backops.core.models import FileAdapterContext, FileAdapterResult
from backops.core.agents.base import RecoveryAgent

log = logger.bind(component="FileAdapter")
_TOOL_CALL_LIMIT = 50


class FileAdapter(RecoveryAgent):
    """One recovery agent for single-file adaptation."""

    def rewrite(
        self,
        context: FileAdapterContext,
        *,
        existence_check: ExistenceCheck | None = None,
        check_chain: CheckChain | None = None,
    ) -> FileAdapterResult:
        """Return checked contents while disposing of all private task changes.

        The caller's worktree is only overlaid during existence checks and is
        restored on every exit. Checker infrastructure errors abort the run.
        """
        self.reset_token_usage()
        try:
            with FileAdapterToolkit(
                Path(context.project_path),
                context.file_path,
                existence_check=existence_check,
                check_chain=check_chain,
                create_mode=context.create_mode,
                corresponding_file_mode=context.corresponding_file_mode,
                original_content=context.original_content,
                current_content=context.current_content,
                source_commit=context.source_commit,
                source_commit_message=context.commit_message,
                upstream_patch=context.upstream_patch,
            ) as toolkit:
                outcome = self._invoke_agent(
                    system_message=FILE_ADAPTER_SYSTEM_PROMPT,
                    toolkit=toolkit,
                    prompt=build_file_adapter_user_prompt(
                        context,
                        git_refs=toolkit.git_refs,
                    ),
                    tool_call_limit=_TOOL_CALL_LIMIT,
                    completion=lambda: toolkit.terminal_output,
                    continuation_prompt=(
                        "Do not stop with plain text. Continue editing with bash or call "
                        "finish_task(status=..., summary=...) to submit or report a blocker."
                    ),
                )
                if toolkit.checker_error is not None:
                    raise toolkit.checker_error
                if toolkit.blocker:
                    return FileAdapterResult(
                        success=False,
                        summary=toolkit.blocker,
                        error=f"blocked: {toolkit.blocker}",
                        token_usage=self._token_usage,
                    )
                if toolkit.no_corresponding_file:
                    return FileAdapterResult(
                        success=True,
                        no_corresponding_file=True,
                        summary=toolkit.summary,
                        token_usage=self._token_usage,
                    )
                if toolkit.no_changes_needed:
                    return FileAdapterResult(
                        success=True,
                        no_changes_needed=True,
                        summary=toolkit.summary,
                        token_usage=self._token_usage,
                    )
                if not toolkit.validation_succeeded():
                    if outcome is None:
                        return FileAdapterResult(
                            success=False,
                            summary=toolkit.summary,
                            error=(
                                f"FileAdapter stopped after reaching the tool-call limit "
                                f"({_TOOL_CALL_LIMIT}) without an accepted submission."
                            ),
                            budget_exceeded=True,
                            token_usage=self._token_usage,
                        )
                    return FileAdapterResult(
                        success=False,
                        summary=toolkit.summary,
                        error="No FileAdapter submission was accepted.",
                        token_usage=self._token_usage,
                    )
                return FileAdapterResult(
                    success=True,
                    target_path=toolkit.target_path(),
                    files=toolkit.accepted_files,
                    summary=toolkit.summary,
                    token_usage=self._token_usage,
                )
        except CheckerError:
            raise
        except Exception as exc:
            log.error("rewrite failed: {}", exc)
            return FileAdapterResult(
                success=False, error=str(exc), token_usage=self._token_usage
            )


__all__ = ["FileAdapter"]
