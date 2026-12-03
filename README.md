# Backops

Backops backports a commit or a patch onto another revision of a git repository
when `git cherry-pick` cannot apply it.

It first tries plain application. For every hunk that fails it extracts the
edit as text operators, locates each one in the target tree, applies them per
file and checks the result. An LLM is called only when a deterministic step
cannot finish the job.

```
source commit or patch --> direct apply --------------------------> patch
          |                      | hunks fail
          v                      v
    text operators --> file remapping --> dependency order --> apply per file --> checks
                                                                               | failure
                                                                               v
                                      operator repair --> whole-file rewrite (LLM)
```

## Requirements

- Python 3.10 or newer, [uv](https://docs.astral.sh/uv/), git.
- The LLM repair stages run model-written shell commands under a Landlock and
  seccomp sandbox. It needs Linux on x86_64 or aarch64 with kernel 6.2 or newer
  (Landlock ABI 3) and `libseccomp.so.2`; a migration that reaches an LLM stage
  without them exits with an error. The deterministic stages have no such
  requirement. Verified on Linux x86_64 only.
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

A changed file whose language has no checker available is listed as unchecked
in the log and is not statically verified.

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

Exit status: `0` when a patch was produced, `1` when the migration failed (git
error, missing checker, sandbox unavailable, or a result that did not pass
validation), `2` for a usage error.

## LLM configuration

`provider.yml` is read only when a migration reaches an LLM repair stage, so a
deterministic backport needs no model access.

```bash
cp provider.yml.example provider.yml
uv run backops migrate --source <commit> --target <branch> --provider openai --model gpt-4o
```

Provider blocks: `openai`, any OpenAI-compatible server as `vllm`, `gemini`,
`deepseek` and `glm`. `provider.yml.example` lists the fields of each.

## Not included

The BackportBench evaluation harness and the baseline runners are not part of
this repository.

## License

MIT
