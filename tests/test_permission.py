"""验证权限闸门和实际工具分发，不调用模型 API 或真实 Shell。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from langchain_core.messages import AIMessage, ToolMessage
from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.tools.cron import CronScheduler
from lota.middleware import permission
from lota.tools import files, shell


class PermissionTest(unittest.IsolatedAsyncioTestCase):
  """覆盖硬拒绝、命令规则和越界文件操作。"""

  def setUp(self):
    """创建临时工作区，默认禁止测试意外请求真实输入。"""
    temporary = TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    root = Path(temporary.name).resolve()
    self.workspace = root / "workspace"
    self.workspace.mkdir()
    self.outside = root / "outside"
    self.outside.mkdir()
    (self.workspace / "link").symlink_to(
      self.outside, target_is_directory=True
    )
    self.enterContext(patch.object(workspace, "WORKDIR", self.workspace))
    self.enterContext(patch("builtins.print"))
    self.input_mock = self.enterContext(patch(
      "builtins.input", side_effect=AssertionError("Unexpected approval")
    ))


  async def run_tool(self, name: str, args: dict) -> ToolMessage:
    """通过真实 Agent 循环执行一次工具，并验证结果配对。

    Args:
        name: 工具名称。
        args: 调用参数。

    Returns:
        回传模型的工具结果消息。
    """
    request = AIMessage(content="", tool_calls=[{
      "name": name, "args": args, "id": "call-1",
    }])
    final = AIMessage(content="done")
    model = ToolCallingModel(responses=[request, final])
    agent = build_agent(model, CronScheduler())
    state = await agent.ainvoke({"messages": []})
    self.assertEqual(state["messages"][-1].content, final.content)
    self.assertEqual(len(model.calls), 2)
    result = state["messages"][1]
    self.assertIsInstance(result, ToolMessage)
    self.assertEqual(result.tool_call_id, "call-1")
    self.assertEqual(result.name, name)
    return result


  async def test_tool_call_logs_args_and_result_once(self):
    """成功、拒绝和校验失败都统一记录工具日志。"""
    calls = [
      ("write_file", {"path": "demo.txt", "content": "你好\n" * 100}, []),
      ("bash", {"command": "sudo ls"}, [
        "\n[blocked] Blocked: 'sudo' is on the deny list",
      ]),
      ("bash", {"command": "rm x"}, [
        "\n[blocked] Potentially destructive command",
      ]),
      ("read_file", {}, []),
    ]
    for name, args, notices in calls:
      with (
        self.subTest(tool=name, args=args),
        patch("builtins.print") as output,
      ):
        result = await self.run_tool(name, args)
        self.assertEqual([item.args[0] for item in output.call_args_list], [
          f"\033[33m> {name}\033[0m",
          f"\033[32m   Args: {args!r}\033[0m",
          *notices,
          f"\033[90m{result.text[:200]}\033[0m",
        ])


  async def test_tool_log_preview_does_not_truncate_result(self):
    """终端只预览 200 字符，工具仍返回完整内容。"""
    content = "你" * 201
    (self.workspace / "demo.txt").write_text(content, encoding="utf-8")
    with patch("builtins.print") as output:
      result = await self.run_tool("read_file", {"path": "demo.txt"})
    self.assertEqual(result.content, content)
    self.assertEqual(output.call_args.args, (f"\033[90m{content[:200]}\033[0m",))


  async def test_hard_deny_never_prompts_or_executes(self):
    """硬拒绝优先，所有拒绝项都不能启动子进程。"""
    with patch.object(shell.subprocess, "run") as run:
      for command in permission.DENY_LIST:
        with self.subTest(command=command):
          result = await self.run_tool("bash", {"command": command})
          self.assertEqual(result.content, "Permission denied.")
      run.assert_not_called()
    self.input_mock.assert_not_called()


  async def test_command_rules(self):
    """匹配命令位置、大小写和原章子串规则，不误判相似单词。"""
    destructive = [
      "rm file.txt", "/usr/bin/rm file.txt", "command rm file.txt",
      "DEL file.txt", "echo ready; rm file.txt",
      "echo ready && del file.txt", "echo ready || RM file.txt",
      "echo ready | del file.txt", "echo ready & rm file.txt",
      "(del file.txt)", "rm; echo ready", "echo ready\nRM file.txt",
      "echo value > /etc/example", "chmod 777 file.txt",
    ]
    ordinary = [
      "ls", "model list", "delimiter file.txt", "echo del file.txt",
      "echo; delimiter file.txt",
    ]
    for command in destructive + ordinary:
      with self.subTest(command=command):
        reason = permission.check_rules("bash", {"command": command})
        self.assertEqual(bool(reason), command in destructive)


  async def test_potentially_destructive_shell_is_blocked_without_prompt(self):
    """命中原审批规则的命令直接拒绝，不执行也不等待用户。"""
    with patch.object(shell.subprocess, "run") as run:
      result = await self.run_tool("bash", {"command": "rm file.txt"})
    self.assertEqual(result.content, "Permission denied.")
    run.assert_not_called()
    self.input_mock.assert_not_called()


  async def test_workspace_operations_do_not_prompt(self):
    """普通 Shell 和工作区内读写、内部链接、Glob 直接放行。"""
    with patch.object(shell.subprocess, "run") as run:
      run.return_value = Mock(stdout="hello", stderr="")
      result = await self.run_tool("bash", {"command": "echo hello"})
      self.assertEqual(result.content, "hello")
      run.assert_called_once()
    await self.run_tool("write_file", {"path": "demo.txt", "content": "hello"})
    await self.run_tool("edit_file", {
      "path": "demo.txt", "old_text": "hello", "new_text": "world",
    })
    (self.workspace / "internal.txt").symlink_to(
      self.workspace / "demo.txt"
    )
    for path in ["demo.txt", str(self.workspace / "demo.txt"), "internal.txt"]:
      self.assertEqual(
        (await self.run_tool("read_file", {"path": path})).content, "world"
      )
    await self.run_tool("glob", {"pattern": "*.txt"})
    self.input_mock.assert_not_called()


  async def test_outside_files_are_blocked(self):
    """直接拒绝越界读写和编辑，覆盖绝对路径和符号链接。"""
    target = self.outside / "demo.txt"
    target.write_text("unchanged", encoding="utf-8")
    for path in ["../outside/demo.txt", str(target), "link/demo.txt"]:
      calls = [
        ("read_file", {"path": path}),
        ("write_file", {"path": path, "content": "changed"}),
        ("edit_file", {
          "path": path, "old_text": "unchanged", "new_text": "changed",
        }),
      ]
      for name, args in calls:
        with self.subTest(path=path, tool=name):
          result = await self.run_tool(name, args)
          self.assertEqual(result.content, "Permission denied.")
          self.assertEqual(target.read_text(encoding="utf-8"), "unchanged")
    self.input_mock.assert_not_called()


  async def test_outside_glob_is_blocked(self):
    """越界 Glob 无论是否有匹配项都不执行搜索。"""
    (self.outside / "demo.txt").touch()
    cases = [
      "../outside/*.txt", str(self.outside / "*.txt"),
      "link/*.txt", "../outside/*.missing",
    ]
    with patch.object(files, "glob_paths") as search:
      for pattern in cases:
        with self.subTest(pattern=pattern):
          result = await self.run_tool("glob", {"pattern": pattern})
          self.assertEqual(result.content, "Permission denied.")
    search.assert_not_called()


  async def test_workspace_glob_checks_pattern_only(self):
    """工作区内模式直接通过，通配符匹配到的外部链接不会额外审批。"""
    target = self.outside / "demo.txt"
    target.touch()
    (self.workspace / "external.txt").symlink_to(target)
    for pattern, expected in [
      ("*.txt", "external.txt"),
      (str(self.workspace / "*.txt"), str(self.workspace / "external.txt")),
      ("l*/*.txt", "link/demo.txt"),
    ]:
      with self.subTest(pattern=pattern):
        result = await self.run_tool("glob", {"pattern": pattern})
        self.assertEqual(result.content, expected)
    self.input_mock.assert_not_called()


  async def test_denied_write_does_not_create_directories(self):
    """拒绝新建外部文件时，连父目录也不能创建。"""
    result = await self.run_tool("write_file", {
      "path": "../outside/nested/demo.txt", "content": "hello",
    })
    self.assertEqual(result.content, "Permission denied.")
    self.assertFalse((self.outside / "nested").exists())


  async def test_invalid_args_fail_before_rules(self):
    """缺失或错误类型参数直接回传校验错误，不执行工具。"""
    calls = [
      ("bash", {}),
      ("bash", {"command": None}),
      ("read_file", {"path": 123}),
      ("glob", {}),
      ("glob", {"pattern": None}),
      ("write_file", {"path": "../outside/demo.txt"}),
      ("edit_file", {"path": "../outside/demo.txt", "old_text": "hello"}),
    ]
    with patch.object(shell.subprocess, "run") as run:
      for name, args in calls:
        with self.subTest(tool=name, args=args):
          self.assertTrue(
            (await self.run_tool(name, args)).content.startswith("Error:")
          )
      run.assert_not_called()
    self.input_mock.assert_not_called()


  async def test_denial_keeps_later_tool_results(self):
    """拒绝一项调用不影响同批后续调用及各自的结果 ID。"""
    request = AIMessage(content="", tool_calls=[
      {"name": "bash", "args": {"command": "sudo ls"}, "id": "denied"},
      {"name": "glob", "args": {"pattern": "*.missing"}, "id": "allowed"},
    ])
    model = ToolCallingModel(responses=[request, AIMessage(content="done")])
    agent = build_agent(model, CronScheduler())
    state = await agent.ainvoke({"messages": []})
    results = [
      item for item in state["messages"] if isinstance(item, ToolMessage)
    ]
    self.assertEqual(
      [(item.tool_call_id, item.content) for item in results],
      [("denied", "Permission denied."), ("allowed", "(no matches)")],
    )
    self.input_mock.assert_not_called()
