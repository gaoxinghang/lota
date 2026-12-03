"""从用户配置加载 MCP 工具，并复用服务会话。"""

import json
import logging
import os
from asyncio import timeout
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from string import Template
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools


MCP_CONFIG_PATH = Path.home() / ".config/lota/mcp.json"
logger = logging.getLogger(__name__)


async def load_tools(path: Path, sessions: AsyncExitStack) -> list[BaseTool]:
  """从配置发现工具，保持会话直到服务退出。

  Args:
      path: 用户自己的 MCP 配置文件。
      sessions: 服务退出时关闭会话的栈，与加载操作处于同一异步任务。

  Returns:
      配置中列出且成功加载的工具。
  """
  try:
    servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
    if not isinstance(servers, dict):
      raise ValueError("mcpServers must be an object")
  except FileNotFoundError:
    return []
  except (OSError, ValueError, TypeError, KeyError):
    logger.warning("无法读取 MCP 配置：%s", path)
    return []

  tools = []
  for name, settings in servers.items():
    try:
      connection_config = dict(settings)
      allowed = connection_config.pop("tools")
      if not isinstance(allowed, list) or not allowed:
        raise ValueError("tools must be a non-empty list")
      if connection_config.setdefault("transport", "stdio") == "stdio":
        connection_config.setdefault("args", [])
      for field in ("env", "headers"):
        if field in connection_config:
          connection_config[field] = {
            key: Template(value).substitute(os.environ)
            for key, value in connection_config[field].items()
          }
      connection_config["session_kwargs"] = {
        "read_timeout_seconds": timedelta(seconds=60),
      }
      client = MultiServerMCPClient({name: connection_config})

      async with AsyncExitStack() as pending, timeout(30):
        session = await pending.enter_async_context(client.session(name))
        offered = await load_mcp_tools(session)
        selected = [tool for tool in offered if tool.name in allowed]
        if not selected:
          logger.warning("MCP 服务没有列出配置的工具：%s", name)
          continue
        for tool in selected:
          tool.name = f"mcp_{name}_{tool.name}"
          tool.handle_tool_error = True
        sessions.push_async_callback(pending.pop_all().aclose)
        tools.extend(selected)
    except Exception as exc:
      logger.warning("MCP 服务加载失败：%s（%s）", name, type(exc).__name__)

  return tools
