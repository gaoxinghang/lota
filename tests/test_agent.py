"""使用真实 Agent 和预设模型回复验证分发，不请求外部 API。"""

import unittest
from asyncio import sleep
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from langchain_core.messages import (
  AIMessage, HumanMessage, SystemMessage, ToolMessage,
)
from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.tools.cron import CronScheduler


class AgentTest(unittest.IsolatedAsyncioTestCase):
  """验证停止条件、串行执行、错误回传和跨轮历史。"""

  def setUp(self):
    """创建隔离工作区，禁止意外请求用户输入。"""
    temporary = self.enterContext(TemporaryDirectory())
    self.workspace = Path(temporary).resolve()
    self.enterContext(patch.object(workspace, "WORKDIR", self.workspace))
    self.print_log = self.enterContext(patch("builtins.print"))
    self.enterContext(patch(
      "builtins.input", side_effect=AssertionError("Unexpected input")
    ))


  async def run_agent(self, model, history):
    """运行真实 Agent 并返回完整历史。

    Args:
        model: 使用预设回复的测试模型。
        history: 传给 Agent 的消息列表。

    Returns:
        包含模型回复和工具结果的消息列表。
    """
    agent = build_agent(model, CronScheduler())
    result = await agent.ainvoke({"messages": history})
    return result["messages"]


  def test_registered_tools(self):
    """检查工具注册、同步 Bash 参数和 Agent 的提示词。"""
    model = ToolCallingModel(responses=[AIMessage(content="done")])
    with patch("lota.agent.create_agent") as create:
      build_agent(model, CronScheduler(), speak_replies=True)

    create.assert_called_once()
    tools = create.call_args.kwargs["tools"]
    self.assertEqual(set(signature(tools[0]).parameters), {"command"})
    self.assertEqual([tool.__name__ for tool in tools], [
      "bash", "read_file", "write_file", "edit_file", "glob", "get_weather",
      "web_search", "load_skill", "schedule_cron", "list_crons", "cancel_cron",
    ])
    prompt = create.call_args.kwargs["system_prompt"]
    self.assertNotIn("可用工具：", prompt)
    self.assertIn("到点会把定时计划的提示词当作用户消息执行。", prompt)
    self.assertIn("本次已注册的 MCP 工具：无。", prompt)
    self.assertIn("最终回复会被语音播报。", prompt)


  def test_default_registers_cron_without_playback_prompt(self):
    """定时工具不依赖语音播报，默认提示词不提播报。"""
    model = ToolCallingModel(responses=[AIMessage(content="done")])
    with patch("lota.agent.create_agent") as create:
      build_agent(model, CronScheduler())

    options = create.call_args.kwargs
    tool_names = {tool.__name__ for tool in options["tools"]}
    self.assertTrue({"schedule_cron", "list_crons", "cancel_cron"} <= tool_names)
    self.assertIn("定时计划", options["system_prompt"])
    self.assertNotIn("播报", options["system_prompt"])


  async def test_cron_methods_work_as_tools(self):
    """Agent 可直接调用同一个调度器的创建和查看方法。"""
    request = AIMessage(content="", tool_calls=[
      {
        "name": "schedule_cron",
        "args": {"cron": "0 9 * * *", "prompt": "run tests"},
        "id": "schedule",
      },
      {"name": "list_crons", "args": {}, "id": "list"},
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    messages = await self.run_agent(model, [])
    scheduled, listed = [
      message for message in messages if isinstance(message, ToolMessage)
    ]

    self.assertEqual(scheduled.status, "success")
    self.assertTrue(scheduled.text.startswith("Scheduled cron_"))
    job_id = scheduled.text.split()[1].removesuffix(":")
    self.assertEqual(
      listed.text, f"{job_id}: 0 9 * * * (recurring) -> run tests",
    )


  def write_review_skill(self) -> str:
    """写入供集成测试使用的代码审查技能并返回全文。"""
    manifest = self.workspace / "skills" / "review" / "SKILL.md"
    manifest.parent.mkdir(parents=True)
    content = "---\nname: review\ndescription: 审查代码\n---\n\n# 审查正文\n"
    manifest.write_text(content, encoding="utf-8")
    return content


  async def test_skill_catalog_and_results(self):
    """首轮只发目录，工具加载正文，路径形状的名称按未知技能处理。"""
    content = self.write_review_skill()
    request = AIMessage(content="", tool_calls=[
      {
        "name": "load_skill",
        "args": {"name": "review"},
        "id": "skill-1",
      },
      {
        "name": "load_skill",
        "args": {"name": "skills/review/SKILL.md"},
        "id": "skill-2",
      },
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    messages = await self.run_agent(model, [HumanMessage(content="审查")])

    system = model.calls[0][0]
    self.assertIn("- review: 审查代码", system.text)
    self.assertIn("`load_skill`", system.text)
    self.assertNotIn("# 审查正文", system.text)

    loaded, unknown = [
      item for item in messages if isinstance(item, ToolMessage)
    ]
    self.assertEqual((loaded.tool_call_id, loaded.content), ("skill-1", content))
    self.assertIn(loaded, model.calls[1])
    self.assertEqual((unknown.tool_call_id, unknown.status), ("skill-2", "error"))
    self.assertIn("Unknown skill", unknown.text)
    self.assertIn("Available: review", unknown.text)
    self.assertNotIn("# 审查正文", unknown.text)


  async def test_no_tool_calls(self):
    """没有工具调用时直接结束，系统提示仅发给模型，不进入历史。"""
    model = ToolCallingModel(responses=[AIMessage(content="done")])
    history = [HumanMessage(content="hi")]
    messages = await self.run_agent(model, history)
    self.assertEqual(messages[:-1], history)
    self.assertEqual(messages[-1].content, "done")
    self.assertEqual(len(model.calls), 1)
    system, *conversation = model.calls[0]
    self.assertIsInstance(system, SystemMessage)
    self.assertIn("你叫lota", system.text)
    self.assertEqual(conversation, history)


  async def test_dispatch_order_and_result_ids(self):
    """同批写入和读取按顺序执行，并用调用 ID 配对结果。"""
    request = AIMessage(content="", tool_calls=[
      {
        "name": "write_file",
        "args": {"path": "demo.txt", "content": "hello"},
        "id": "write-1",
      },
      {
        "name": "read_file", "args": {"path": "demo.txt"}, "id": "read-1",
      },
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    history = [HumanMessage(content="write then read")]
    messages = await self.run_agent(model, history)
    results = [item for item in messages if isinstance(item, ToolMessage)]
    self.assertEqual(
      [(item.name, item.tool_call_id, item.content) for item in results],
      [
        ("write_file", "write-1", "Wrote 5 characters to demo.txt"),
        ("read_file", "read-1", "hello"),
      ],
    )
    self.assertEqual(len(model.calls), 2)
    self.assertEqual(model.calls[-1][0], model.calls[0][0])
    self.assertEqual(model.calls[-1][1:], messages[:-1])


  async def test_tool_log_previews_result_without_truncating_it(self):
    """工具日志记录参数和预览，给模型的结果仍然完整。"""
    content = "你" * 201
    (self.workspace / "demo.txt").write_text(content, encoding="utf-8")
    args = {"path": "demo.txt"}
    request = AIMessage(content="", tool_calls=[
      {"name": "read_file", "args": args, "id": "read"},
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    messages = await self.run_agent(model, [])

    self.assertEqual(messages[1].text, content)
    self.assertEqual([call.args[0] for call in self.print_log.call_args_list], [
      "\033[33m> read_file\033[0m",
      f"\033[32m   Args: {args!r}\033[0m",
      f"\033[90m{content[:200]}\033[0m",
    ])


  async def test_awaits_each_async_tool_before_starting_the_next(self):
    """同批次的异步工具也要等上一个完成才开始。"""
    events = []

    async def web_search(query: str) -> str:
      """返回预设结果，并让出事件循环。"""
      events.append((query, "start"))
      await sleep(0)
      events.append((query, "end"))
      return query

    request = AIMessage(content="", tool_calls=[
      {"name": "web_search", "args": {"query": query}, "id": query}
      for query in ("first", "second")
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    with patch("lota.agent.web_search", web_search):
      messages = await self.run_agent(model, [])

    self.assertEqual(events, [
      ("first", "start"), ("first", "end"),
      ("second", "start"), ("second", "end"),
    ])
    self.assertEqual(
      [item.text for item in messages if isinstance(item, ToolMessage)],
      ["first", "second"],
    )


  async def test_multiple_tool_rounds(self):
    """模型可连续请求多轮工具，直到返回无工具调用的回复。"""
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[{
        "name": "write_file",
        "args": {"path": "demo.txt", "content": "hello"},
        "id": "write-1",
      }]),
      AIMessage(content="", tool_calls=[{
        "name": "read_file", "args": {"path": "demo.txt"}, "id": "read-1",
      }]),
      AIMessage(content="", tool_calls=[{
        "name": "glob",
        "args": {"pattern": "*.txt"},
        "id": "glob-1",
      }]),
      AIMessage(content="done"),
    ])
    history = [HumanMessage(content="write then read")]
    messages = await self.run_agent(model, history)
    self.assertEqual(len(model.calls), 4)
    self.assertEqual(model.calls[-1][1:], messages[:-1])
    self.assertEqual(messages[-2].content, "demo.txt")
    self.assertEqual(messages[-1].content, "done")


  async def test_bash_os_error_returns_to_model(self):
    """Shell 操作系统错误回传模型，不终止 Agent。"""
    request = AIMessage(content="", tool_calls=[
      {"name": "bash", "args": {"command": "echo hello"}, "id": "bash-1"},
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    with patch(
      "lota.tools.shell.subprocess.run", side_effect=OSError("failed")
    ):
      messages = await self.run_agent(model, [])
    result = messages[1]
    self.assertIsInstance(result, ToolMessage)
    self.assertEqual(result.content, "Error: failed")
    self.assertEqual(result.tool_call_id, "bash-1")
    self.assertEqual(result.name, "bash")
    self.assertEqual(len(model.calls), 2)


  async def test_tool_errors_return_to_model(self):
    """未知工具、参数错误和文件错误不打断同批后续调用。"""
    request = AIMessage(content="", tool_calls=[
      {"name": "unknown", "args": {}, "id": "unknown-1"},
      {"name": "write_file", "args": {}, "id": "invalid-1"},
      {"name": "read_file", "args": {"path": "missing.txt"}, "id": "read-1"},
      {"name": "glob", "args": {"pattern": "*.missing"}, "id": "glob-1"},
    ])
    model = ToolCallingModel(responses=[
      request, AIMessage(content="try again"),
    ])
    messages = await self.run_agent(model, [])
    results = [item for item in messages if isinstance(item, ToolMessage)]
    self.assertEqual(
      [item.tool_call_id for item in results],
      ["unknown-1", "invalid-1", "read-1", "glob-1"],
    )
    self.assertEqual(results[0].content, "Error: Unknown tool: unknown")
    self.assertTrue(all(item.status == "error" for item in results[:3]))
    self.assertEqual(results[-1].content, "(no matches)")
    self.assertEqual(len(model.calls), 2)


  async def test_tool_value_error_returns_to_model(self):
    """工具内部的业务参数错误仍以原来的 Error 格式回传。"""
    request = AIMessage(content="", tool_calls=[
      {
        "name": "read_file", "args": {"path": "demo.txt", "limit": 0},
        "id": "read-1",
      },
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    messages = await self.run_agent(model, [])
    self.assertEqual(
      messages[1].content, "Error: limit must be a positive integer"
    )


  async def test_unhandled_error_propagates(self):
    """不扩大原有异常捕获范围，意外异常仍向调用方抛出。"""
    request = AIMessage(content="", tool_calls=[
      {"name": "bash", "args": {"command": "echo hello"}, "id": "bash-1"},
    ])
    model = ToolCallingModel(responses=[request])
    with patch(
      "lota.tools.shell.subprocess.run", side_effect=RuntimeError("bug")
    ):
      with self.assertRaisesRegex(RuntimeError, "bug"):
        await self.run_agent(model, [])
