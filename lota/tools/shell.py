"""Shell 工具，执行权限由 Agent 中间件审批。"""

import subprocess

from langchain_core.tools import tool

from lota import workspace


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


@tool("bash")
def parent_bash(command: str, run_in_background: bool = False) -> str:
  """在启动时的工作目录同步执行 shell 命令。

  Args:
      command: 要执行的 shell 命令。
      run_in_background: 预留参数，当前只能省略或传 False。

  Returns:
      合并后的标准输出和错误输出，最多 50000 字符。
      无输出时为 "(no output)"，超时返回 "Error: Timeout (120s)"。

  Raises:
      ValueError: 请求了尚未支持的后台执行。
      OSError: 子进程无法启动，例如工作目录不存在。
  """
  if run_in_background:
    raise ValueError("Background execution is not supported yet.")
  return _run_bash(command)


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
