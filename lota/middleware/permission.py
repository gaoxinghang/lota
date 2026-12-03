"""工具执行前校验参数，拒绝命中权限规则的操作。"""

import re
from collections.abc import Awaitable, Callable
from langchain.agents.middleware import ToolCallRequest, wrap_tool_call
from langchain_core.messages import ToolMessage
from lota import workspace


DENY_LIST = [
  "rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if=", "> /dev/sda",
]
DESTRUCTIVE_COMMAND_WORD = re.compile(
  r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


def check_rules(tool_name: str, args: dict) -> str | None:
  """判断文件路径、Glob 模式越界或潜在破坏性命令是否应拒绝。

  Args:
      tool_name: 已注册的工具名称。
      args: 已通过工具 Schema 校验的调用参数。

  Returns:
      应拒绝时返回原因，否则返回 None。

  Raises:
      OSError: 文件路径无法解析。
      ValueError: 文件路径无效。
  """
  path_args = {
    "read_file": "path",
    "write_file": "path",
    "edit_file": "path",
    "glob": "pattern",
  }
  if tool_name in path_args:
    path = (workspace.WORKDIR / args[path_args[tool_name]]).resolve()
    if not path.is_relative_to(workspace.WORKDIR):
      return "Access outside workspace"

  if tool_name == "bash":
    command = args["command"]
    for pattern in DENY_LIST:
      if pattern in command:
        return f"Blocked: '{pattern}' is on the deny list"
    if DESTRUCTIVE_COMMAND_WORD.search(command) or any(
      pattern in command for pattern in ["rm ", "> /etc/", "chmod 777"]
    ):
      return "Potentially destructive command"
  return None


def _denial(request: ToolCallRequest) -> str | None:
  """校验参数，返回拒绝原因；没有命中规则时返回 None。"""
  call = request.tool_call
  if request.tool is None:
    raise ValueError(f"Unknown tool: {call['name']}")
  request.tool.get_input_schema().model_validate(call["args"])
  return check_rules(call["name"], call["args"])


def _error_result(request: ToolCallRequest, output: str) -> ToolMessage:
  """用原始工具调用 ID 配对拒绝或错误结果。"""
  call = request.tool_call
  return ToolMessage(
    content=output, tool_call_id=call["id"], name=call["name"], status="error",
  )


@wrap_tool_call
async def async_permission_middleware(
  request: ToolCallRequest,
  handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
) -> ToolMessage:
  """校验工具参数和权限，将拒绝或错误回传给模型。"""
  try:
    reason = _denial(request)
    if reason is None:
      return await handler(request)
  except (OSError, ValueError) as exc:
    return _error_result(request, f"Error: {exc}")

  print(f"\n[blocked] {reason}")
  return _error_result(request, "Permission denied.")
