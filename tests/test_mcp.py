"""离线验证真实的 MCP 工具发现、调用和会话复用。"""

import asyncio
import json
import socket
import sys
import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from langchain_core.messages import AIMessage, ToolMessage
from mcp.server.fastmcp import FastMCP
from uvicorn import Config, Server
from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.main import build_run_turn
from lota.tools.cron import CronScheduler
from lota.tools.mcp import load_tools


FAKE_SERVER = '''
import os
from mcp.server.fastmcp import FastMCP

server = FastMCP("test", log_level="ERROR")
calls = 0

@server.tool()
def echo(text: str) -> str:
  """返回文本和同一进程内的调用次数。"""
  global calls
  calls += 1
  return f"{os.environ['MCP_TEST_PREFIX']}:{text}:{calls}"

@server.tool()
def fail() -> str:
  """返回一个工具错误。"""
  raise ValueError("expected failure")

@server.tool()
def hidden() -> str:
  """返回未配置的工具内容。"""
  return "hidden"

server.run()
'''


class MCPTest(unittest.IsolatedAsyncioTestCase):
  """在临时目录启动 MCP 测试子进程，不使用浏览器或外部网络。"""

  def setUp(self):
    """为配置和 Agent 提供独立工作区。"""
    directory = self.enterContext(TemporaryDirectory())
    self.workdir = Path(directory).resolve()
    self.config = self.workdir / "mcp.json"
    self.enterContext(patch.object(workspace, "WORKDIR", self.workdir))
    self.enterContext(patch.dict("os.environ", {"LOTA_MCP_TEST": "echo"}))
    self.server = {
      "command": sys.executable,
      "args": ["-c", FAKE_SERVER],
      "env": {"MCP_TEST_PREFIX": "${LOTA_MCP_TEST}"},
      "tools": ["echo", "fail"],
    }


  async def test_no_config_disables_mcp(self):
    """没有配置时不尝试创建 MCP 客户端。"""
    with patch("lota.tools.mcp.MultiServerMCPClient") as client:
      async with AsyncExitStack() as sessions:
        self.assertEqual(await load_tools(self.config, sessions), [])
      client.assert_not_called()


  async def test_uses_one_session_across_agent_turns(self):
    """工具发现后复用同一个子进程，会话内的状态跨回合保留。"""
    self.config.write_text(json.dumps({
      "mcpServers": {"local": self.server, "other": self.server},
    }), encoding="utf-8")
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[{
        "name": "mcp_local_echo", "args": {"text": "one"}, "id": "call-1",
      }]),
      AIMessage(content="第一轮"),
      AIMessage(content="", tool_calls=[{
        "name": "mcp_local_echo", "args": {"text": "two"}, "id": "call-2",
      }]),
      AIMessage(content="第二轮"),
    ])
    with patch("builtins.print"):
      async with AsyncExitStack() as sessions:
        tools = await load_tools(self.config, sessions)
        self.assertEqual({tool.name for tool in tools}, {
          "mcp_local_echo", "mcp_local_fail", "mcp_other_echo", "mcp_other_fail",
        })
        run_turn = build_run_turn(build_agent(model, CronScheduler(), tools))
        self.assertEqual(await run_turn("第一轮请求"), "第一轮")
        self.assertEqual(await run_turn("第二轮请求"), "第二轮")
    prompt = model.calls[0][0].text
    names = "、".join(tool.name for tool in tools)
    self.assertIn(f"本次已注册的 MCP 工具：{names}。", prompt)
    self.assertNotIn("mcp_local_hidden", prompt)
    self.assertEqual([
      (message.tool_call_id, message.text) for message in model.calls[-1]
      if isinstance(message, ToolMessage)
    ], [("call-1", "echo:one:1"), ("call-2", "echo:two:2")])


  async def test_streamable_http(self):
    """通过回环地址接入真实的 Streamable HTTP 服务。"""
    server = FastMCP(
      "local_http", json_response=True, stateless_http=True, log_level="ERROR",
    )

    @server.tool()
    def echo(text: str) -> str:
      """原样返回文本。"""
      return text

    listener = self.enterContext(socket.socket())
    listener.bind(("127.0.0.1", 0))
    _, port = listener.getsockname()
    http = Server(Config(server.streamable_http_app(), log_level="error"))
    running = asyncio.create_task(http.serve(sockets=[listener]))
    try:
      async with asyncio.timeout(5):
        while not http.started:
          await asyncio.sleep(0.01)
      self.config.write_text(json.dumps({"mcpServers": {"http": {
        "transport": "streamable_http",
        "url": f"http://127.0.0.1:{port}/mcp",
        "tools": ["echo"],
      }}}), encoding="utf-8")
      async with AsyncExitStack() as sessions:
        tool, = await load_tools(self.config, sessions)
        result = await tool.ainvoke({
          "name": tool.name, "args": {"text": "hello"}, "id": "echo",
          "type": "tool_call",
        })
      self.assertEqual((tool.name, result.text), ("mcp_http_echo", "hello"))
    finally:
      http.should_exit = True
      await asyncio.wait_for(running, timeout=5)


  async def test_broken_server_does_not_block_others(self):
    """跳过无法启动的服务，已连接和后续服务均可用。"""
    self.config.write_text(json.dumps({"mcpServers": {
      "first": self.server,
      "broken": self.server | {"command": str(self.workdir / "not-found")},
      "last": self.server,
    }}), encoding="utf-8")
    async with AsyncExitStack() as sessions:
      with self.assertLogs("lota.tools.mcp", level="WARNING") as logs:
        tools = await load_tools(self.config, sessions)
      self.assertIn("broken", "\n".join(logs.output))
      self.assertEqual([tool.name for tool in tools], [
        "mcp_first_echo", "mcp_first_fail", "mcp_last_echo", "mcp_last_fail",
      ])
      error = await tools[-1].ainvoke({
        "name": "mcp_last_fail", "args": {}, "id": "fail", "type": "tool_call",
      })
      self.assertEqual(error.status, "error")
      self.assertIn("expected failure", error.text)
