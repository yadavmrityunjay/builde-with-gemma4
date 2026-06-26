from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import click
from ollama import ResponseError, chat


DEFAULT_MODEL = "gemma4:26b"
MAX_INPUT_CHARS = 60_000

SYSTEM_PROMPT = """You are a strict senior Python code reviewer.
Review only the supplied Python code or git diff.
Prioritize correctness bugs, security issues, maintainability problems, and missing tests.
Be specific and actionable. If there are no serious issues, say so clearly.
Return Markdown with these exact sections:

## Summary
## Findings
## Suggested Fixes
## Tests to Add
"""


@dataclass
class ReviewResult:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ns: int | None = None


def run_git_diff(args: list[str]) -> str:
    result = subprocess.run(
        ["git", "diff", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise click.ClickException(result.stderr.strip() or "Failed to read git diff.")
    return result.stdout.strip()


def get_review_diff() -> str:
    staged_diff = run_git_diff(["--staged"])
    if staged_diff:
        return staged_diff
    return run_git_diff([])


def read_python_file(path: Path, allow_all: bool) -> tuple[str, str]:
    if not path.exists():
        raise click.ClickException(f"File not found: {path}")
    if not path.is_file():
        raise click.ClickException(f"Not a file: {path}")
    if path.suffix != ".py" and not allow_all:
        raise click.ClickException(
            f"Unsupported file type: {path}. Only .py files are reviewed by default. "
            "Use --all to override."
        )

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise click.ClickException(f"Could not read {path} as UTF-8 text.") from exc
    except OSError as exc:
        raise click.ClickException(f"Could not read {path}: {exc}") from exc

    return str(path), content


def build_file_payload(files: list[tuple[str, str]]) -> str:
    sections = []
    for file_path, content in files:
        sections.append(f'<file path="{file_path}">\n{content}\n</file>')
    return "\n\n".join(sections)


def ensure_input_size(prompt: str) -> None:
    if len(prompt) > MAX_INPUT_CHARS:
        raise click.ClickException(
            f"Input is too large ({len(prompt):,} characters). "
            "Review fewer files or a smaller diff."
        )


def read_response_value(response: object, key: str) -> object:
    if isinstance(response, dict):
        return response.get(key)
    return getattr(response, key, None)


def print_usage(result: ReviewResult) -> None:
    if result.prompt_tokens is None and result.completion_tokens is None:
        click.echo(
            "Token usage: Ollama did not return token counts for this response.",
            err=True,
        )
        return

    total_tokens = (result.prompt_tokens or 0) + (result.completion_tokens or 0)
    click.echo(
        "Token usage: "
        f"prompt={result.prompt_tokens or 0}, "
        f"completion={result.completion_tokens or 0}, "
        f"total={total_tokens}",
        err=True,
    )
    if result.total_duration_ns:
        duration_seconds = result.total_duration_ns / 1_000_000_000
        click.echo(f"Model duration: {duration_seconds:.2f}s", err=True)


def start_progress(label: str) -> tuple[threading.Event, threading.Thread, dict[str, int]]:
    stop_event = threading.Event()
    state = {"chars": 0}
    use_spinner = sys.stderr.isatty()

    def spin() -> None:
        frames = "|/-\\"
        index = 0
        while not stop_event.is_set():
            if use_spinner:
                frame = frames[index % len(frames)]
                message = f"\r{frame} {label} generated {state['chars']} characters..."
                click.echo(message, nl=False, err=True)
                sys.stderr.flush()
                index += 1
                time.sleep(0.15)
            else:
                click.echo(
                    f"{label} generated {state['chars']} characters...",
                    err=True,
                )
                time.sleep(5)
        if use_spinner:
            click.echo("\r" + " " * 80 + "\r", nl=False, err=True)
        else:
            click.echo(
                f"{label} complete; generated {state['chars']} characters.",
                err=True,
            )
        sys.stderr.flush()

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    return stop_event, thread, state


def review_with_ollama(model: str, review_kind: str, payload: str) -> ReviewResult:
    user_prompt = f"""Review this {review_kind}.

Focus on:
- correctness bugs
- security issues
- maintainability problems
- missing or weak tests

Content:

{payload}
"""
    ensure_input_size(SYSTEM_PROMPT + user_prompt)

    stop_event, progress_thread, progress_state = start_progress(
        f"Processing with {model}"
    )
    chunks: list[str] = []
    final_response: object | None = None

    try:
        stream = chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
        )
        for chunk in stream:
            final_response = chunk
            message = read_response_value(chunk, "message")
            content = read_response_value(message, "content")
            if content:
                chunks.append(str(content))
                progress_state["chars"] += len(str(content))
    except ResponseError as exc:
        message = str(exc)
        if "not found" in message.lower() or "pull" in message.lower():
            raise click.ClickException(
                f"Ollama model '{model}' is not available. Run: ollama pull {model}"
            ) from exc
        raise click.ClickException(f"Ollama returned an error: {message}") from exc
    except Exception as exc:
        raise click.ClickException(
            "Could not connect to Ollama. Make sure Ollama is running, then try again."
        ) from exc
    finally:
        stop_event.set()
        progress_thread.join()

    content = "".join(chunks)
    if not content:
        raise click.ClickException("Ollama returned an empty response.")

    return ReviewResult(
        content=content.strip(),
        prompt_tokens=read_response_value(final_response, "prompt_eval_count"),
        completion_tokens=read_response_value(final_response, "eval_count"),
        total_duration_ns=read_response_value(final_response, "total_duration"),
    )


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Local Ollama model to use for review.",
)
@click.pass_context
def cli(ctx: click.Context, model: str) -> None:
    """Review Python code locally with Ollama and Gemma 4."""
    ctx.obj = {"model": model}


@cli.command("diff")
@click.pass_context
def review_diff(ctx: click.Context) -> None:
    """Review the staged git diff, or the unstaged diff if nothing is staged."""
    diff = get_review_diff()
    if not diff:
        click.echo("No diff found.")
        return

    review = review_with_ollama(ctx.obj["model"], "git diff", diff)
    click.echo(review.content)
    print_usage(review)


@cli.command("files")
@click.option(
    "--all",
    "allow_all",
    is_flag=True,
    help="Allow non-.py files to be reviewed.",
)
@click.argument(
    "file_paths",
    nargs=-1,
    type=click.Path(path_type=Path),
    required=True,
)
@click.pass_context
def review_files(ctx: click.Context, allow_all: bool, file_paths: tuple[Path, ...]) -> None:
    """Review one or more Python files."""
    files = [read_python_file(path, allow_all) for path in file_paths]
    payload = build_file_payload(files)
    review = review_with_ollama(ctx.obj["model"], "Python file set", payload)
    click.echo(review.content)
    print_usage(review)


if __name__ == "__main__":
    cli()
