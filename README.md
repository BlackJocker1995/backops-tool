# Backops

Backops backports a commit or a patch onto another revision of a git repository
when `git cherry-pick` cannot apply it. Every edit is placed by deterministic
steps first, and an LLM is called only for the hunks those steps cannot finish.

- **Deterministic first.** A migration that succeeds without repair needs no
  model access, no API key, and no network.
- **Sandboxed repair.** Model-written shell commands run under Landlock and
  seccomp, without network access.
- **Checked output.** Each changed file is validated with a checker for its
  language before the patch is emitted.

## How it works

A backport fails when the target revision has drifted from the source: the
lines around the edit changed, the file was renamed or moved, the edited
function was restructured. Backops therefore treats the patch not as one text
block but as a set of small, independently locatable edits:

1. **Direct apply.** The patch is applied with git first; hunks that land
   cleanly need no further work.
2. **Operators.** Each remaining hunk is decomposed into text operators —
   insert, delete, replace, move, plus create/delete file — each carrying its
   surrounding source lines as anchors. An anchor spans the edit's own
   context, not the whole hunk, so an edit survives drift that breaks the
   hunk around it.
3. **Relocation.** A file the patch touches is mapped onto the target tree:
   exact path first, then same-basename matches, then retrieval by the
   declared names (functions, classes, variables) the source file shares with
   candidate target files. A tree-diff comparison locates the code each
   operator anchors on inside the matched file.
4. **Apply and check.** A file's operators are applied in dependency order,
   and the merged file is re-checked with a checker for its language. Checks
   are differential: diagnostics of the original target are subtracted, so
   only defects the edit itself introduces can fail the group.
5. **Repair only on failure.** A failed group goes to an LLM repair agent,
   which first adjusts the operators' context and code to re-place the edit;
   if that is not enough, a second agent rewrites the whole file. Both run
   model-written shell commands in the sandbox described under Requirements.

```
source commit or patch --> direct apply --------------------------> patch
          |                      | hunks fail
          v                      v
    text operators --> file remapping --> dependency order --> apply per file --> checks
                                                                               | failure
                                                                               v
                                      operator repair --> whole-file rewrite (LLM)
```

### Example

Upstream fixes token validation by rejecting revoked tokens:

```diff
--- a/auth/session.py
+++ b/auth/session.py
@@ -40,6 +40,8 @@ def validate_token(token, now):
     if token.issued_at + LIFETIME < now:
         raise InvalidToken("expired")
+    if token.revoked:
+        raise InvalidToken("revoked")
     return True
```

On the target branch the function was renamed to `verify_token`, moved to
`auth/token.py`, and the expiry test now reads `if token.is_expired(now):`.
`git cherry-pick` conflicts on the hunk's context lines. Backops:

1. fails direct apply and extracts one insert operator: payload
   `if token.revoked: / raise InvalidToken("revoked")`, anchored by the line
   before it (`raise InvalidToken("expired")`) and the line after it
   (`return True`);
2. finds `auth/session.py` absent in the target and relocates the file by the
   names it declares (`InvalidToken`, `validate_token`) to `auth/token.py`;
3. matches the anchors inside the renamed `verify_token` — anchors are the
   edit's own context lines, so the renamed header and the refactored expiry
   test around them do not block placement — and inserts the payload after
   the expiry branch;
4. re-checks the merged file with pyright, subtracting the original target's
   diagnostics, and emits the unified diff.

Every stage reports what it could not verify: a file whose language has no
checker available is listed as unchecked, never counted as clean.

## Requirements

- Python 3.10 or newer, [uv](https://docs.astral.sh/uv/), git.
- The LLM repair stages run model-written shell commands under a Landlock and
  seccomp sandbox. They need Linux on x86_64 or aarch64 with kernel 6.2 or
  newer (Landlock ABI 3) and `libseccomp.so.2`; a migration that reaches an LLM
  stage without them exits with an error. The deterministic stages have no such
  requirement.
- The static checks after applying are optional. Each checker is found on
  `PATH` or under `$BACKOPS_TOOLS_DIR` (default
  `~/.local/share/backops-v2-tools`):

| Files | Checker | Location under `$BACKOPS_TOOLS_DIR` |
| --- | --- | --- |
| Python | pyright | `node/node_modules/.bin/pyright` |
| TypeScript, JavaScript | tsc and `@types/node` | `node/node_modules/.bin/tsc`, `node/node_modules/@types/node` |
| Java | javac | `jdk/bin/javac` |
| Linux kernel C | clang | `llvm/bin/clang` |
| Relocation by tree diff, all languages | GumTree and a JDK | `gumtree/<version>/`, `jdk/bin/java` |

A changed file whose language has no checker available is reported as
unchecked in the log; it is never counted as clean without a checker.

## Install

```bash
git clone https://github.com/BlackJocker1995/backops-tool.git
cd backops-tool
uv sync
```

## Use

Backport a commit of the repository onto another branch, tag or commit:

```bash
uv run backops migrate --source <commit> --target <branch> [--repo PATH] [-o FILE]
```

`--repo` defaults to the current directory and `--target` to `HEAD`. The result
is a unified diff against the target revision, written to stdout or to the
`-o` file.

Backport a patch that lives outside the repository:

```bash
uv run backops migrate --patch fix.patch --target v1.4.2 --repo PATH/TO/REPO
git format-patch -1 --stdout <commit> | uv run backops migrate --patch - --target maintenance
```

With `--source`, the diff, commit message and pre-image of the commit are read
from git, which gives the relocation more context than a bare patch carries.

The repository is left untouched: the work happens in a temporary worktree that
`--keep` preserves.

### Options

| Option | Meaning |
| --- | --- |
| `--repo PATH` | Repository to work in (default: current directory). |
| `--source REF` | Commit in `--repo` to backport; mutually exclusive with `--patch`. |
| `--patch FILE` | Unified-diff file to backport; `-` reads stdin. |
| `--target REF` | Target branch, tag or commit (default: `HEAD`). |
| `-o FILE` | Write the result patch here (default and `-`: stdout). |
| `--keep` | Keep the temporary worktree in place for debugging. |
| `--provider NAME` | Provider block in `provider.yml` for the repair stages (default: `vllm`). |
| `--provider-yml PATH` | Path to `provider.yml` (default: `provider.yml` in the backops checkout root). |
| `--model NAME` | Model for the repair stages (default: the provider block's model). |
| `--checkpatch-fix` / `--no-checkpatch-fix` | Linux kernel trees only: run `scripts/checkpatch.pl --fix` on the result (on by default). |
| `-v` / `-vv` | Verbose logging; `-vv` for trace. |

Exit status: `0` when a patch was produced, `1` when the migration failed (git
error, missing checker, sandbox unavailable, or no usable patch was produced),
`2` for a usage error.

## LLM configuration

`provider.yml` is read only when a migration reaches an LLM repair stage, so a
deterministic backport needs no model access.

```bash
cp provider.yml.example provider.yml
uv run backops migrate --source <commit> --target <branch> --provider openai --model gpt-4o
```

Provider blocks: `openai`, any OpenAI-compatible server as `vllm`, `gemini`,
`deepseek` and `glm`. `provider.yml.example` lists the fields of each; pass a
different file with `--provider-yml`.

## License

MIT
