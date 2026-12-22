"""The one piece of the deploy recipe that has behaviour of its own: the sync loop."""

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest
import typer

from grepogram.cli import app

LOOP = Path(__file__).resolve().parent.parent / "deploy" / "sync-loop.sh"


@pytest.mark.parametrize("interval", ["15 min", "0", "-5", "1.5"])
def test_the_sync_loop_refuses_an_interval_that_would_not_pause(
    tmp_path: Path, interval: str
) -> None:
    ran = tmp_path / "ran"
    stub = tmp_path / "grepogram"
    stub.write_text(f"#!/bin/sh\necho sync >> '{ran}'\n")
    stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "SYNC_INTERVAL_S": interval}
    completed = subprocess.run(
        ["sh", str(LOOP)], env=env, capture_output=True, text=True, timeout=10
    )
    assert completed.returncode == 2
    assert "SYNC_INTERVAL_S" in completed.stderr
    assert not ran.exists()


def test_the_cli_service_does_not_depend_on_the_server() -> None:
    """``docker compose run sync ...`` edits the config, so it must work while ``mcp`` cannot
    start: Compose would start a dependency first and give up when it fails."""
    compose = (LOOP.parent / "compose.yml").read_text()
    sync_service = re.search(r"^  sync:\n(.*?)(?=^  \S)", compose, re.M | re.S)
    assert sync_service is not None and "\n    depends_on:" not in sync_service[1]


def _documented(text: str) -> list[tuple[str, bool]]:
    """The ``grepogram`` commands a README spells out, each with whether it stands in a fenced
    block, to be run as written, or in an inline code span, which may only name a command."""
    fenced: list[str] = []
    prose: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
            continue
        (fenced if inside else prose).append(line)
    spans = [(line, True) for line in fenced]
    # a span may wrap onto the next line
    spans += [
        (" ".join(span.split()), False) for span in re.findall(r"`([^`]+)`", "\n".join(prose))
    ]
    found: list[tuple[str, bool]] = []
    for span, block in spans:
        command = re.search(r"(?:^\s*|sync |uv run )(grepogram .+)", span)
        if command and "..." not in span and "…" not in span:
            found.append((command.group(1), block))
    return found


@pytest.mark.parametrize("readme", ["README.md", "deploy/README.md"])
def test_documented_commands_parse(readme: str) -> None:
    commands = _documented((LOOP.parents[1] / readme).read_text(encoding="utf-8"))
    assert any(fenced for _, fenced in commands)
    for command, fenced in commands:
        plain = re.sub(r"\[[^\]]*\]", "", command)  # optional parts go, placeholders get a value
        filled = re.sub(r"<(?!command)[^>]*>", "1", plain.replace("<dir>", "."))
        words = shlex.split(filled, comments=True)[1:]
        if words and words[0] in ("--help", "--version", "<command>"):
            continue  # nothing to check, or a placeholder
        node: Any = typer.main.get_command(app)
        while hasattr(node, "commands") and words and words[0] in node.commands:
            node = node.commands[words.pop(0)]
        unknown = hasattr(node, "commands") and words and not words[0].startswith("-")
        assert not unknown, f"{readme}: no such command: {command}"
        # parses the options and requires the arguments, and runs nothing; a command named
        # in a sentence may leave them out
        try:
            node.make_context(node.name, list(words), resilient_parsing=not fenced)
        except Exception as exc:
            raise AssertionError(f"{readme}: {command}: {exc}") from exc
