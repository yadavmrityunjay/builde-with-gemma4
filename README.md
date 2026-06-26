# Python Code Reviewer with Ollama and Gemma 4

A local CLI tool that reviews Python code with an Ollama model. It can review the current git diff or one or more selected Python files, then prints Markdown feedback with findings, suggested fixes, and tests to add.

The default model is `gemma4:26b`.

## Features

- Reviews staged git changes first, then falls back to unstaged changes.
- Reviews one or more `.py` files directly.
- Streams progress while the local model is processing.
- Prints Ollama token usage when the model returns it.
- Keeps review output structured as Markdown.
- Runs locally through Ollama; code is not sent to a hosted API by this tool.

## Requirements

- Python 3.10+
- `uv`
- Ollama installed and running
- A local Ollama model, by default:

```bash
ollama pull gemma4:26b
```

Start Ollama if it is not already running:

```bash
ollama serve
```

## Install Dependencies

From the project root:

```bash
uv sync
```

## Usage

Show help:

```bash
uv run python main.py --help
```

Review the current git diff:

```bash
uv run python main.py diff
```

The `diff` command checks `git diff --staged` first. If there are no staged changes, it falls back to `git diff`. If neither has changes, it prints:

```text
No diff found.
```

Review one or more Python files:

```bash
uv run python main.py files calcy.py
```

```bash
uv run python main.py files main.py calcy.py
```

Use a different local Ollama model:

```bash
uv run python main.py --model gemma4:latest files calcy.py
```

Allow non-`.py` files:

```bash
uv run python main.py files --all build_with_gemma4.ipynb
```

## Output

The review is printed to stdout with these sections:

```markdown
## Summary
## Findings
## Suggested Fixes
## Tests to Add
```

Progress and usage metadata are printed to stderr. Example:

```text
Processing with gemma4:26b generated 1200 characters...
Processing with gemma4:26b complete; generated 2969 characters.
Token usage: prompt=490, completion=1373, total=1863
Model duration: 63.45s
```

When running in a real terminal, progress is shown as a spinner. When output is captured by an IDE or test runner, progress is printed periodically instead of flooding the log.

## Error Handling

If the selected model is missing, the CLI suggests pulling it:

```text
Ollama model 'gemma4:26b' is not available. Run: ollama pull gemma4:26b
```

If Ollama is not running, the CLI prints:

```text
Could not connect to Ollama. Make sure Ollama is running, then try again.
```

If the input is too large, review fewer files or a smaller diff.

## Development Checks

Compile-check the CLI:

```bash
python -m py_compile main.py
```

Run the basic CLI checks:

```bash
uv run python main.py --help
uv run python main.py diff
uv run python main.py files calcy.py
```
