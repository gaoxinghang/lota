"""Shell 工具，执行权限由 Agent 中间件审批。"""

import subprocess

from langchain_core.tools import BaseTool, tool
from pydantic import StrictBool

from lota import workspace
from lota.tools.background import BackgroundManager


@tool
def bash(command: str) -> str:
  """在启动时的工作目录执行 shell 命令，并返回合并后的输出。

  Args:
      command: 要执行的 shell 命令。

  Returns:
      标准输出与错误输出，最多 50000 字符；无输出时为 "(no output)"。
      超时返回 "Error: Timeout (120s)"。

  Raises:
      OSError: 子进程无法启动，例如工作目录不存在。
  """
  return _run_bash(command)


def build_parent_bash(background: BackgroundManager) -> BaseTool:
  """创建能向父 Agent 的后台管理器提交命令的 Shell 工具。

  Args:
      background: 当前父 Agent 的后台任务管理器。

  Returns:
      默认同步执行、可显式请求后台执行的 bash 工具。
  """

  @tool("bash")
  def parent_bash(command: str, run_in_background: StrictBool = False) -> str:
    """在启动时的工作目录执行 shell 命令。

    Args:
        command: 要执行的 shell 命令。
        run_in_background: 仅独立命令可以在后台执行，默认为 False。

    Returns:
        合并后的命令输出，或后台任务编号。

    Raises:
        ValueError: 请求后台执行时命令为空。
        OSError: 同步命令或后台线程无法启动。
    """
    if run_in_background:
      task_id = background.start(command)
      return f"Background task {task_id} started."
    return _run_bash(command)

  return parent_bash


def _run_bash(command: str) -> str:
  """同步运行命令，合并并截断子进程输出。"""
  try:
    done = subprocess.run(
      command,
      shell=True,
      cwd=workspace.WORKDIR,
      capture_output=True,
      text=True,
      errors="replace",
      timeout=120,
    )
  except subprocess.TimeoutExpired:
    return "Error: Timeout (120s)"

  output = (done.stdout + done.stderr).strip()
  return output[:50000] if output else "(no output)"
