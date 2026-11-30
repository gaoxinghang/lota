"""执行后台 Shell 命令，并收集已完成的结果。"""

import os
import signal
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Literal


@dataclass(frozen=True)
class BackgroundResult:
  """一条已经结束的后台命令结果。

  Attributes:
      task_id: 后台任务编号。
      status: 命令成功完成或失败。
      output: 截断后的命令输出，或失败原因。
  """

  task_id: str
  status: Literal["completed", "failed"]
  output: str


class BackgroundManager:
  """管理单个父 Agent 的后台命令和待收取结果。"""

  def __init__(self, workdir: Path) -> None:
    """创建独立的后台任务队列。

    Args:
        workdir: 后台命令的工作目录。
    """
    self._workdir = workdir
    self._ids = count(1)
    self._completed: Queue[BackgroundResult] = Queue()


  def start(self, command: str) -> str:
    """提交已通过权限检查的命令，不等待它执行完毕。

    Args:
        command: 非空的 Shell 命令。

    Returns:
        本管理器分配的后台任务编号。

    Raises:
        ValueError: 命令为空。
        OSError: 后台线程无法启动。
    """
    if not command.strip():
      raise ValueError("Background command cannot be empty")

    task_id = f"bg_{next(self._ids):04d}"
    worker = Thread(target=self._run, args=(task_id, command), daemon=True)
    try:
      worker.start()
    except RuntimeError as exc:
      raise OSError("Could not start background worker") from exc
    return task_id


  def collect(self) -> list[BackgroundResult]:
    """不等待运行中的任务，取走已完成的结果，每条只返回一次。"""
    results = []
    while True:
      try:
        results.append(self._completed.get_nowait())
      except Empty:
        return results


  def _run(self, task_id: str, command: str) -> None:
    """执行命令并根据退出码或异常提交一条结果。"""
    try:
      with subprocess.Popen(
        command,
        shell=True,
        cwd=self._workdir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=os.name == "posix",
      ) as process:
        try:
          stdout, stderr = process.communicate(timeout=120)
        finally:
          if os.name == "posix":
            with suppress(ProcessLookupError):
              os.killpg(process.pid, signal.SIGKILL)
          elif process.returncode is None:
            process.kill()
    except subprocess.TimeoutExpired:
      result = BackgroundResult(task_id, "failed", "Error: Timeout (120s)")
    except (OSError, ValueError) as exc:
      result = BackgroundResult(task_id, "failed", f"Error: {exc}")
    else:
      output = (stdout + stderr).strip()[:50000] or "(no output)"
      if process.returncode == 0:
        result = BackgroundResult(task_id, "completed", output)
      else:
        error = f"Error: command exited with status {process.returncode}"
        result = BackgroundResult(task_id, "failed", f"{error}\n{output}")

    self._completed.put(result)
