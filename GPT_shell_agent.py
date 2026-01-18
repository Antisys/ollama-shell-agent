#!/usr/bin/env python3
import asyncio
import json
import os
import re
import requests
import pyperclip
from typing import List, Dict, Any
from pathlib import Path
import shlex

from textual.app import App, ComposeResult, on
from textual.containers import VerticalScroll
from textual.widgets import Static, Input, Footer, Header
from textual import events

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5-coder:7b"
TASKS_FILE = "tasks.json"


def ollama_generate(prompt: str, model: str = MODEL) -> str:
    """Synchronous call to Ollama (used in a background thread)."""
    try:
        # main request: non-stream, longer timeout
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=300,  # bumped from 90 → 300
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception:
        # fallback: streaming mode
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": 0.0},
                },
                timeout=300,
            )
            out = []
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line.decode())
                    if "response" in chunk:
                        out.append(chunk["response"])
                except:
                    pass
            return "".join(out).strip()
        except Exception as e:
            return f"[OLLAMA ERROR] {e}"


async def ollama_generate_async(prompt: str, model: str = MODEL) -> str:
    """Async wrapper so Ollama calls don't block the Textual event loop."""
    return await asyncio.to_thread(ollama_generate, prompt, model)


def save_json(path: str, data: Any):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


class AIOutput(VerticalScroll):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def compose(self) -> ComposeResult:
        yield Static("", id="output-text", markup=True)

    def write(self, text: str) -> None:
        self.lines.append(text)
        content = "\n".join(self.lines[-120:])
        self.query_one("#output-text", Static).update(content)
        self.scroll_end(animate=False)


class StatusBar(Static):
    def __init__(self):
        super().__init__("[yellow]◉ IDLE[/]", id="status")


async def exec_cmd(cmd: str):
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    return proc.returncode, out.decode(errors="ignore"), err.decode(errors="ignore")


class GPTShellApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }
    Header {
        background: $accent;
        height: 1;
    }
    AIOutput {
        height: 1fr;
        border: tall green;
        padding: 1;
        background: #0d1117;
        color: #c9d1d9;
    }
    Input {
        height: 3;
        border: tall orange;
        margin: 1 2;
        background: #21262d;
        color: #c9d1d9;
    }
    StatusBar {
        dock: top;
        height: 1;
        width: 100%;
        background: $surface;
        text-align: right;
        padding-right: 2;
    }
    Footer {
        background: $accent-darken-3;
        height: 1;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("c", "copy_output", "Copy recent output"),
        ("y", "copy_output", "Copy recent output"),
        ("ctrl+l", "clear_log", "Clear log"),
    ]

    def __init__(self):
        super().__init__()
        self.phase = "waiting_goal"
        self.goal: str = ""
        self.tasks: List[Dict[str, Any]] = []
        self.base = Path().resolve()
        self.is_executing: bool = False  # track if a runner is active

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield StatusBar()
        yield AIOutput()
        yield Input(placeholder="→ Enter goal or command …", id="input")
        yield Footer()

    async def on_mount(self) -> None:
        self.output = self.query_one(AIOutput)
        self.input_box = self.query_one(Input)
        self.status = self.query_one(StatusBar)

        self.output.write("[bold green]GPT Shell Agent – Step 1b + exec + questions[/]")
        self.output.write("[yellow]Enter a goal or a question[/]")
        self.output.write("[dim]Tip: 'c' or 'y' copies last ~20 lines[/]")

        self.set_interval(4, self.update_heartbeat)

    def update_heartbeat(self) -> None:
        if self.phase == "waiting_goal":
            txt = "[yellow]◉ WAITING FOR GOAL[/]"
        elif self.phase == "planning":
            txt = "[cyan]◉ PLANNING[/]"
        else:
            txt = "[green]◉ EXECUTING[/]"
        self.status.update(txt)

    async def create_initial_plan(self, goal: str) -> List[Dict[str, Any]]:
        self.phase = "planning"
        self.status.update("[cyan]◉ PLANNING[/]")

        prompt = (
            "You are a task planner. Break the following high-level goal into small, "
            "sequential, executable shell commands.\n\n"
            "Return ONLY a valid JSON array of strings.\n"
            'Example: ["ls -la", "pwd"]\n\n'
            f"Goal: {goal}\n"
        )

        self.output.write("[dim]Asking LLM to plan...[/]")

        # NON-BLOCKING: call Ollama in a background thread
        raw = await ollama_generate_async(prompt)

        cleaned = raw.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned.split("```", 2)[1].strip()

        try:
            steps = json.loads(cleaned)
            if not isinstance(steps, list):
                steps = []
        except:
            steps = [goal]

        # Append new tasks after existing ones
        start_id = len(self.tasks) + 1
        new_tasks = [
            {"id": start_id + i, "step": s.strip(), "status": "pending"}
            for i, s in enumerate(steps) if s.strip()
        ]

        self.tasks.extend(new_tasks)
        save_json(TASKS_FILE, self.tasks)

        self.output.write(f"[green]Planned {len(new_tasks)} steps:[/]")
        for t in new_tasks:
            self.output.write(f"  {t['id']}. {t['step']}")
        self.output.write("─" * 60)

        self.phase = "executing"

        # Start runner only if one is not already active
        if not self.is_executing and self.tasks:
            self.is_executing = True
            asyncio.create_task(self.run_tasks())

        return new_tasks

    async def run_tasks(self):
        for t in self.tasks:
            if t.get("status") != "pending":
                continue

            step = t["step"]

            toks = shlex.split(step)
            for tok in toks:
                p = Path(tok)
                if p.exists() and p.is_dir():
                    if self.base not in p.resolve().parents and p.resolve() != self.base:
                        self.output.write(f"[yellow]Outside project folder: {p} — allow? (y/n)[/]")
                        # Pause execution; phase stays executing; is_executing stays True
                        return

            self.output.write(f"[cyan]$ {step}[/]")
            code, out, err = await exec_cmd(step)

            if out:
                for line in out.rstrip().splitlines():
                    self.output.write(line)
            if err:
                for line in err.rstrip().splitlines():
                    self.output.write(f"[red]{line}[/]")

            t["status"] = "done" if code == 0 else "error"
            save_json(TASKS_FILE, self.tasks)

        # Finished all pending tasks
        self.is_executing = False
        self.phase = "waiting_goal"
        self.status.update("[yellow]◉ WAITING FOR NEXT GOAL[/]")

    @on(Input.Submitted, "#input")
    async def on_input_submitted(self, event: events.Event) -> None:
        value = event.value.strip()
        if not value:
            return

        self.output.write(f"[bold blue]You:[/] {value}")
        self.input_box.value = ""

        low = value.lower()

        # Handle y/n for outside-project-folder confirmation
        if self.phase != "waiting_goal" and low in ("y", "n"):
            if low == "y":
                asyncio.create_task(self.run_tasks())
            else:
                self.output.write("[red]Cancelled[/]")
                self.phase = "waiting_goal"
                self.is_executing = False
                self.status.update("[yellow]◉ WAITING FOR NEXT GOAL[/]")
            return

        # Question handling (works in all phases)
        question_like = any(
            w in low for w in [
                "what", "why", "how", "explain", "analyze", "describe",
                "interpret", "tell me", "show me", "?", "meaning", "purpose"
            ]
        )
        if question_like:
            self.output.write("[dim]Querying LLM...[/]")
            # NON-BLOCKING: background thread for LLM
            ans = await ollama_generate_async(value)
            self.output.write(ans)
            return

        # Otherwise: treat as a new goal even if tasks are already running
        self.goal = value
        self.output.write(f"[green]Goal added:[/] {self.goal}")
        asyncio.create_task(self.create_initial_plan(self.goal))

    async def action_clear_log(self) -> None:
        self.query_one(AIOutput).lines.clear()
        self.query_one(AIOutput).write("[dim]Log cleared[/]")

    def action_copy_output(self) -> None:
        if not self.output.lines:
            return
        recent = "\n".join(self.output.lines[-20:]).strip()
        if not recent:
            return
        try:
            pyperclip.copy(recent)
        except:
            pass


if __name__ == "__main__":
    GPTShellApp().run()

