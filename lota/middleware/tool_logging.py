"""按请求顺序执行并记录 Agent 的工具调用。"""

from asyncio import Lock
from collections.abc import Awaitable, Callable
from langchain.agents.middleware import (
  AgentMiddleware, ToolCallRequest, wrap_tool_call,
)
from langchain_core.messages import ToolMessage


def build_tool_logging() -> AgentMiddleware:
  """创建 Agent 的串行工具日志中间件。

  Returns:
      等待每个工具调用完成，再处理下一个调用的中间件。
  """
  lock = Lock()  # 异步工具节点会用 gather 并发提交同批调用。

  @wrap_tool_call
  async def tool_logging(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
  ) -> ToolMessage:
    """打印工具名、完整参数和结果的前 200 个字符。"""
    async with lock:
      call = request.tool_call
      print(f"\033[33m> {call['name']}\033[0m")
      print(f"\033[32m   Args: {call['args']!r}\033[0m")
      try:
        result = await handler(request)
      except (OSError, ValueError) as exc:
        result = ToolMessage(
          content=f"Error: {exc}", tool_call_id=call["id"],
          name=call["name"], status="error",
        )
      print(f"\033[90m{result.text[:200]}\033[0m")
      return result

  return tool_logging
