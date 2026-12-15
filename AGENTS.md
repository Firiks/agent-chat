## Code style (every agent and every human)

Follow the surrounding code's conventions, except where it breaks a rule below: existing violations
are not a pattern to copy. KISS, SOLID, DRY; keep it simple and think security first.

## Working rules

- Never document a command, path or step you have not run or read from source; mark the rest
  `UNVERIFIED:`. Shared files carry no facts that rot: no exact counts (a `~` estimate at most), no
  `file:line` pointers (name a class, method, constant or grep string), no minor versions.
- Create or replace files with the Write tool, never with shell heredocs (they break on quoting).
- Propose the smallest change that solves the problem; no new abstraction layers (shared service
  classes, multi-file layouts) unless the developer asks: describe one in a sentence and wait.
  Reusing a pattern the code already has is not a new layer.
- Fix obvious issues and confirmed review findings in code you touch, tight and small, not deferred.
- No premature optimization: build the straightforward version and prove it on real data. Add locks,
  uniqueness, dedupe, caching, batching, retries, extra states or timers only against a measured
  problem you name (a prod row, a log line, a timing). Re-runs must be idempotent; guards fail
  loudly (throw, `last_error`, log). This rule is for new code: features that already exist stay,
  no refactor to remove them.
- Read files before writing; skip files over 100 KB unless needed; think end to end; search the
  whole tree before concluding. Don't guess APIs, versions, flags or package names: read the code
  or docs and say where you found it (library code is in `.venv/Lib/site-packages/`).
- Keep docs updated.

**Code**
- Readable beats compact. Developer reads this code; dense one-liners, nested ternaries or walls of comment text both slow him down.
- Name variables after the domain object, do not use generic names that are hard to figure out what variable is sup`posed to hold.
- One idea per line. Name intermediate results instead of nesting calls or packing arithmetic into one expression.
- Comprehensions get one `for` and at most one simple `if`; anything more becomes a loop.
- No nested conditional expressions. Split long boolean conditions into named booleans.
- Keyword arguments when a call passes several values of the same type.
- A blank line between the logical steps of a function; a small named helper instead of a clever expression.

**Comments and docstrings**
- No walls of text in code. Explanations, reasoning and background belong in Markdown files; code keeps short pointers to them. This applies to every file with comments: Python, shell and PowerShell scripts, `docker-compose.yml`, `pyproject.toml`.
- A comment is at most two lines and says why, not what.
- A docstring is a one-line summary, plus at most a few lines for units, a formula or a non-obvious contract (six lines in total).
- No history in comments ("tried X first", "used to"); commit messages hold history.
- Reasoning, trade-offs and worked examples go to `docs/`, and the comment points there.
- Existing code predates these rules.

**Reuse before you write**
- Search the whole tree first. Reuse instead of copying.
- No abstract base class for one implementation; propose one when two variants share real code.

## Preferences
- Use subagents when sweeping or editing many files, prefer subagent approach in general.
- Thorough in reasoning, short and factual in output. No sycophantic openers or closing fluff. No emojis or em-dashes.
- Use context7 MCP to get actual code snippets. Call it from `eval`, not bash (the
  `mcp__context7_*` / `query-docs` bash commands do not exist in this shell):
  `await tool.mcp__context7_resolve_library_id({libraryName: "<name>", query: "<topic>"})`,
  then `await tool.mcp__context7_que`ry_docs({libraryId: "<returned id>", query: "<topic>"})`.
  `o2ctl mcp list` shows whether the `servers are connected.
- If developer allows you to commit, never add own trailers to commit messages, keep them simple and concise.

## Windows / Git Bash

- In Git Bash, prefix a git command whose argument contains `<ref>:<path>` with
  `MSYS_NO_PATHCONV=1` (e.g. `MSYS_NO_PATHCONV=1 git show origin/develop:.gitlab-ci.yml`);
  otherwise Git Bash rewrites the argument and git reports the file as missing.
- Python is the project venv, `.venv/Scripts/python.exe`. The system `py -3` does not have the
  package installed. No global installs.
- The Grep tool (ripgrep) skips gitignored files, so it finds nothing in `.venv/` or
  `.smart_cache/`; use plain `grep -r` there.
- Count carriage returns with `tr -cd '\r' < file | wc -c`; `grep -c $'\r'` miscounts in this
  shell.
- Preserve existing line endings (many files are CRLF). Avoid `sed -i` on CRLF files, or check and restore line endings afterward.
- git may not be on the PowerShell PATH. Use the full path or run git from Bash.
