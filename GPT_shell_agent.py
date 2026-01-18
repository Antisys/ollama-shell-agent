#!/usr/bin/env python3
import asyncio
import json
import os
import re
import threading
import queue
import pexpect
import requests
from typing import Optional, Dict, Any

from textual.app import App, ComposeResult, on
from textual.containers import VerticalScroll
from textual.widgets import Static, Input, Footer, Header
from textual import events

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5-coder:7b"
HISTORY_FILE = "gpt_shell_history.json"
TASKS_FILE = "tasks.json"
HEARTBEAT_INTERVAL = 4
CMD_TIMEOUT = 12


def ollama_generate(prompt: str, model: str = MODEL) -> str:
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=90,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"[OLLAMA ERROR] {str(e)}"


def extract_json_block(text: str) -> Optional[Dict]:
    # Try to find the last/most complete JSON-like block
    matches = re.findall(r"\{[\s\S]*?\}(?=\s|$)", text)
    if not matches:
        return None
    for m in reversed(matches):  # try last first
        try:
            return json.loads(m)
        except json.JSONDecodeError:
            continue
    return None


def save_json(path: str, data: Any):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def load_json(path: str, default=None) -> Any:
    if not os.path.exists(path):
        return [] if default is None else default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return [] if default is None else default


class AIOutput(VerticalScroll):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def compose(self) -> ComposeResult:
        # Single Static widget to render accumulated output lines
        yield Static("", id="output-text")

    def write(self, text: str) -> None:
        self.lines.append(text)
        self.query_one("#output-text", Static).update("\n".join(self.lines[-80:]))
        self.scroll_end(animate=False)


class StatusBar(Static):
    def __init__(self):
        super().__init__("[yellow]◉ OFFLINE[/]", id="status")


class GPTShellApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }
    Header {
        background: $accent;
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
        margin: 1;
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
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+l", "clear_log", "Clear log"),  # just for help text; key handler does the work
    ]

    def __init__(self):
        super().__init__()
        self.phase = "waiting_goal"  # waiting_goal → planning → executing → waiting_input
        self.current_task: Optional[dict] = None
        self.pending_user_input: Optional[asyncio.Future] = None
        self.goal: str = ""
        self.tasks: list[dict] = []
        self.history: list[str] = load_json(HISTORY_FILE, [])
        self.task_queue: "queue.Queue[dict]" = queue.Queue()
        self.bash: Optional[pexpect.spawn] = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield StatusBar()
        yield AIOutput()
        yield Input(placeholder="→ Enter goal or command …", id="input")
        yield Footer()

    async def on_mount(self) -> None:
        # Start bash
        self.bash = pexpect.spawn("/bin/bash", encoding="utf-8", echo=False)
        self.bash.sendline("export PS1='\\w \\$ '")  # simple prompt
        self.bash.expect(r"\$", timeout=3)

        self.output = self.query_one(AIOutput)
        self.input_box = self.query_one(Input)
        self.status = self.query_one(StatusBar)

        self.output.write("[bold green]GPT Shell Agent – v0.2 fixed[/]")
        self.output.write("[yellow]Enter your high-level goal below and press Enter[/]")

        # Start background heartbeat + worker
        self.set_interval(HEARTBEAT_INTERVAL, self.update_heartbeat)
        threading.Thread(target=self.worker_thread, daemon=True).start()

    def update_heartbeat(self) -> None:
        t = "[green]◉ ALIVE[/]" if self.phase != "waiting_goal" else "[yellow]◉ WAITING GOAL[/]"
        self.status.update(t)

    def worker_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        while True:
            task = self.task_queue.get()
            if task is None:
                break
            loop.run_until_complete(self.process_one_task(task))

    async def process_one_task(self, task: dict):
        self.phase = "executing"
        self.current_task = task

        # UI updates must go through call_from_thread from this worker thread
        self.call_from_thread(
            self.output.write,
            f"\n[bold cyan]Task {task['id']}:[/] {task['step']}",
        )

        last_lines = "\n".join(self.history[-4:]) if self.history else ""
        context = {
            "Goal": self.goal,
            "Current step": task["step"],
            "Recent terminal output": last_lines,
        }

        prompt = (
            "You are an autonomous shell agent. Respond **only** with valid JSON:\n"
            '{"cmd": "the exact command to run"}\n'
            "Do NOT explain. Do NOT use markdown. Just the JSON object.\n\n"
            f"Context:\n{json.dumps(context, indent=2)}\n"
        )

        response = ollama_generate(prompt)
        cmd_obj = extract_json_block(response)

        if not cmd_obj or "cmd" not in cmd_obj:
            self.call_from_thread(
                self.output.write,
                "[red]→ LLM did not return valid {cmd: …} JSON[/]",
            )
            task["status"] = "failed"
            self.phase = "executing"  # allow next
            return

        cmd = cmd_obj["cmd"].strip()
        self.call_from_thread(self.output.write, f"[bold]→[/] {cmd}")

        if self.is_dangerous_command(cmd):
            self.call_from_thread(
                self.output.write,
                "[bold magenta]USER CONFIRMATION REQUIRED[/]",
            )
            self.call_from_thread(
                self.output.write,
                f"    Run?   [yellow]{cmd}[/]",
            )
            self.phase = "waiting_input"
            self.pending_user_input = asyncio.Future()
            fut = self.pending_user_input
            response = await fut
            if str(response).strip().lower() not in ("y", "yes", "run", "ok"):
                self.call_from_thread(
                    self.output.write,
                    "[yellow]→ Skipped by user[/]",
                )
                task["status"] = "skipped"
                self.phase = "executing"
                return

        # Execute
        try:
            assert self.bash is not None
            self.bash.sendline(cmd)
            self.bash.expect(r"\$", timeout=CMD_TIMEOUT + 5)
            output = self.bash.before.strip()
            if output:
                self.call_from_thread(
                    self.output.write,
                    f"[dim]{output}[/]",
                )
            self.history.append(f"$ {cmd}\n{output}")
        except pexpect.TIMEOUT:
            self.call_from_thread(
                self.output.write,
                "[red][TIMEOUT after {}s][/red]".format(CMD_TIMEOUT),
            )
            self.history.append(f"$ {cmd}  → TIMEOUT")
        except Exception as e:
            self.call_from_thread(
                self.output.write,
                f"[red]Execution failed: {e}[/]",
            )
            self.history.append(f"$ {cmd}  → ERROR: {e}")

        task["status"] = "done"
        save_json(TASKS_FILE, self.tasks)
        save_json(HISTORY_FILE, self.history[-200:])  # prevent unbounded growth

        self.phase = "executing"
        self.current_task = None

    def is_dangerous_command(self, cmd: str) -> bool:
        dangerous_patterns = [
            r"^sudo\s",
            r"pip install",
            r"apt-get install",
            r"dnf install",
            r"pacman -S",
            r"\brm\s.*-rf",
            r"\brm -rf",
            r":\(\)\s*{\s*:\s*|\s*:\s*}",  # fork bomb etc
            r"\b(nano|vim|vi|micro)\b",
            r"^dd\s",
            r"reboot",
            r"shutdown",
            r"passwd",
        ]
        for pat in dangerous_patterns:
            if re.search(pat, cmd, re.I):
                return True
        return False

    async def create_initial_plan(self, goal: str) -> list[dict]:
        prompt = (
            "Break this goal into small, sequential, executable shell steps.\n"
            "Return **only** a JSON list of strings:\n"
            '["step one", "step two", ...]\n\n'
            f"Goal: {goal}\n"
        )
        raw = ollama_generate(prompt)
        try:
            steps = json.loads(raw)
            if not isinstance(steps, list):
                steps = [goal]
        except Exception:
            steps = [goal]

        tasks = [
            {"id": i + 1, "step": s.strip(), "status": "pending"}
            for i, s in enumerate(steps)
        ]
        save_json(TASKS_FILE, tasks)
        return tasks

    @on(Input.Submitted, "#input")
    async def on_input(self, event: events.Event) -> None:
        value = event.value.strip()
        if not value:
            return

        self.output.write(f"[bold blue]You:[/] {value}")
        self.query_one(Input).value = ""

        if self.phase == "waiting_goal":
            self.goal = value.strip()
            self.output.write(f"[green]Goal set:[/] {self.goal}")
            self.phase = "planning"

            if not load_json(TASKS_FILE):
                self.tasks = await self.create_initial_plan(self.goal)
            else:
                self.tasks = load_json(TASKS_FILE)

            for task in self.tasks:
                if task["status"] == "pending":
                    self.task_queue.put(task)

            self.output.write(f"[dim]→ {len(self.tasks)} tasks loaded/planned[/]")

        elif self.phase == "waiting_input" and self.pending_user_input:
            fut = self.pending_user_input
            self.pending_user_input = None
            fut.set_result(value)

    async def key_ctrl_l(self, event: events.Key) -> None:
        self.query_one(AIOutput).lines.clear()
        self.query_one(AIOutput).write("[dim]Log cleared[/]")

    async def on_shutdown(self):
        if self.bash and self.bash.isalive():
            self.bash.sendintr()
            self.bash.terminate(force=True)


if __name__ == "__main__":
    GPTShellApp().run()
