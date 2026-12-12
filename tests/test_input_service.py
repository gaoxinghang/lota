"""离线验证可选输入、消息处理和服务退出。"""

import asyncio
import json
import os
import pty
import re
import select
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import unittest
from concurrent.futures import Future
from contextlib import redirect_stdout
from http.client import HTTPConnection
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from queue import Queue
from threading import Event
from time import monotonic
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from mcp import McpError
from mcp.types import ErrorData
from prompt_toolkit.formatted_text import fragment_list_to_text
from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.inputs import terminal
from lota.main import MAX_PENDING_MESSAGES, _reply, build_run_turn
from lota.messages import MsgType, InputMessage
from lota.tools.cron import CronScheduler


requires_web = unittest.skipUnless(
  all(find_spec(name) is not None for name in ("fastapi", "uvicorn")),
  "未安装网页依赖：pip install '.[web]'",
)
FAKE_SERVER = '''
import asyncio
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from langchain_core.messages import AIMessageChunk
from lota import main
from lota.inputs import terminal
from lota.tools import cron as cron_tools


cron_scheduled = Event()
cron_checked = Event()
checking_cron = Event()
resume_cron = Event()
mode = os.getenv("LOTA_TEST_CRON")


class ObservedScheduler(cron_tools.CronScheduler):
  """记录登记后的首次检查，也可模拟耗时检查。"""

  def enqueue_due_jobs(self, moment, messages):
    """在任务登记后完成检查时通知测试。"""
    if mode == "seed":
      return
    if mode == "blocked_cron":
      checking_cron.set()
      if not resume_cron.wait(5):
        raise AssertionError("定时检查未放行")
    registered = cron_scheduled.is_set()
    super().enqueue_due_jobs(moment, messages)
    if registered:
      cron_checked.set()


def build_scheduler(path):
  """用服务实际传入的路径初始化调度器。"""
  global scheduler
  scheduler = ObservedScheduler(path)
  if mode in {"1", "seed"}:
    scheduler.schedule_cron("* * * * *", "定时任务", recurring=False)
  return scheduler


if os.getenv("LOTA_TEST_TERMINAL") != "1":
  # 仅伪终端测试使用真实输入框，其他测试用输入管道控制回合。
  terminal.collect_terminal = lambda messages, stop, *_: stop.wait()


async def fake_turn(state, *, stream_mode):
  """提供可等待放行或取消的替身回合。"""
  assert set(stream_mode) == {"values", "messages"}
  yield "values", state
  text = state["messages"][-1].text
  if text == "放行定时检查":
    if not await asyncio.to_thread(checking_cron.wait, 3):
      raise AssertionError("定时检查没有启动")
    resume_cron.set()
  if text == "等待定时检查":
    scheduler.schedule_cron("* * * * *", "定时任务", recurring=False)
    cron_scheduled.set()
    if not await asyncio.to_thread(cron_checked.wait, 3):
      raise AssertionError("回合执行期间没有检查到期任务")
  if text == "等待放行":
    print(text, file=sys.__stderr__, flush=True)
    await asyncio.to_thread(sys.stdin.readline)
  if text == "等待取消":
    chunk = AIMessageChunk(content="正在回复")
    yield "messages", (chunk, {"langgraph_node": "model"})
    print(text, file=sys.__stderr__, flush=True)
    try:
      await asyncio.Future()
    finally:
      print("替身回合已结束", flush=True)
  if text == "检查历史":
    assert all(message.text != "等待取消" for message in state["messages"])


reply = main._reply


async def reply_then_interrupt(run_turn, message):
  """显示指定的最后一条回复后退出，方便断言完整输出。"""
  await reply(run_turn, message)
  if message.text == "定时任务":
    raise KeyboardInterrupt


agent = SimpleNamespace(astream=fake_turn)
mcp_name = os.getenv("LOTA_TEST_MCP")
mcp_tools = [SimpleNamespace(name=mcp_name)] if mcp_name else []


def load_workspace_tools(path, sessions):
  """确认服务从工作目录加载 MCP 配置。"""
  assert path == Path.cwd() / "mcp.json", path
  return mcp_tools


web_patch = nullcontext()
if "--web" in sys.argv:
  from lota.inputs import web

  create_server = web.socket.create_server

  def create_test_server(address, **options):
    """把系统分配的端口写到临时工作目录，供 HTTP 测试连接。"""
    listener = create_server(address, **options)
    if address[1] == 0:
      Path("web.port").write_text(str(listener.getsockname()[1]))
    return listener

  web.WEB_PORT = 0
  web_patch = patch.object(web.socket, "create_server", create_test_server)

with (
  web_patch,
  patch.object(main, "build_agent", return_value=agent),
  patch.object(main, "build_model"),
  patch.object(main, "load_tools", side_effect=load_workspace_tools),
  patch.object(main, "CronScheduler", side_effect=build_scheduler),
  patch.object(main, "_reply", reply_then_interrupt),
):
  main.main()
'''


class InputServiceTest(unittest.TestCase):
  """用伪终端、网页和替身模型验证后台行为。"""

  def setUp(self):
    """为每个测试准备独立的家目录和工作区。"""
    home = tempfile.TemporaryDirectory(prefix="lota-")
    self.addCleanup(home.cleanup)
    self.workdir = Path(home.name) / "workspace"
    self.workdir.mkdir()
    source_dir = str(Path(__file__).resolve().parents[1])
    python_path = os.environ.get("PYTHONPATH")
    self.env = os.environ | {
      "HOME": home.name,
      "PYTHONPATH": os.pathsep.join(filter(None, (source_dir, python_path))),
    }
    self.server_command = [sys.executable, "-c", FAKE_SERVER]


  def _run_server(self):
    """启动一个预期会自行退出的服务进程。"""
    return subprocess.run(
      self.server_command, cwd=self.workdir, env=self.env, capture_output=True,
      text=True, encoding="utf-8", timeout=5,
    )


  def _start(self, stdin=subprocess.PIPE, stdout=subprocess.PIPE):
    """启动后台；使用输出管道时等待并读走欢迎语。"""
    server = subprocess.Popen(
      self.server_command, cwd=self.workdir, env=self.env,
      stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
      text=True, encoding="utf-8",
    )
    self.addCleanup(self._stop, server)
    if server.stdout is not None:
      self.assertEqual(self._read_line(server.stdout), "")
      self.assertEqual(server.stdout.readline().strip(), "你好呀 我是 lota~")
      self.assertEqual(server.stdout.readline(), "\n")
    return server


  def _start_terminal(self):
    """在伪终端启动服务，等到输入框就绪。"""
    master, slave = pty.openpty()
    self.addCleanup(os.close, master)
    self.addCleanup(os.close, slave)
    self.env.update(
      TERM="xterm-256color", LOTA_TEST_TERMINAL="1", PROMPT_TOOLKIT_NO_CPR="1",
    )
    server = self._start(stdin=slave, stdout=slave)
    self._read_terminal_until(master, "[输入]")
    return server, master


  def _read_line(self, stream):
    """在有限时间内等到指定管道输出。"""
    ready, _, _ = select.select([stream], [], [], 5)
    self.assertTrue(ready, "等待后台输出超时")
    return stream.readline().strip()


  def _read_terminal_until(self, fd, expected):
    """读取终端输出，忽略颜色和光标控制码，直到出现预期文字。"""
    deadline = monotonic() + 5
    output = bytearray()
    needle = expected.encode("utf-8")
    while True:
      visible = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", output)
      if needle in visible:
        return visible.decode("utf-8", errors="replace")
      ready, _, _ = select.select([fd], [], [], max(0, deadline - monotonic()))
      self.assertTrue(ready, f"等待 {expected!r} 超时：{output!r}")
      output.extend(os.read(fd, 4096))


  def _stop(self, server):
    """停止后台进程并回收子进程及管道。"""
    if server.poll() is None:
      server.send_signal(signal.SIGINT)
    try:
      server.communicate(timeout=5)
    except subprocess.TimeoutExpired:
      server.kill()
      server.communicate()
      raise


  def test_does_not_list_mcp_tools_at_startup(self):
    """有 MCP 工具时，启动日志也不打印清单。"""
    self.env["LOTA_TEST_MCP"] = "mcp_local_echo"
    self.env["LOTA_TEST_CRON"] = "1"
    result = self._run_server()
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("你好呀 我是 lota~", result.stdout)
    self.assertNotIn("mcp_local_echo", result.stdout)


  def test_terminal_edits_chinese_and_restores_settings_on_exit(self):
    """支持用方向键编辑中文，退出后还原终端设置。"""
    master, slave = pty.openpty()
    self.addCleanup(os.close, master)
    self.addCleanup(os.close, slave)
    input_flags = termios.ICANON | termios.ECHO | termios.ISIG
    original_mode = termios.tcgetattr(slave)[3] & input_flags
    self.env.update(
      TERM="xterm-256color", LOTA_TEST_TERMINAL="1", PROMPT_TOOLKIT_NO_CPR="1",
    )
    server = self._start(stdin=slave, stdout=slave)
    output = self._read_terminal_until(master, "[输入]")
    self.assertIn("你好呀 我是 lota~", output)

    os.write(master, "键盘入".encode("utf-8") + b"\x1b[D")
    self._read_terminal_until(master, "键盘入")

    os.write(master, "输\r".encode("utf-8"))
    self._read_terminal_until(master, "[lota] 键盘输入")

    os.write(master, b"\x03")
    server.wait(timeout=5)
    self.assertEqual(server.returncode, 0)
    self.assertEqual(termios.tcgetattr(slave)[3] & input_flags, original_mode)


  def test_escape_cancels_turn_and_keeps_draft_and_queue(self):
    """伪终端中的 Esc 只取消当前回合，队列和输入草稿仍可使用。"""
    master, slave = pty.openpty()
    self.addCleanup(os.close, master)
    self.addCleanup(os.close, slave)
    self.env.update(
      TERM="xterm-256color", LOTA_TEST_TERMINAL="1", PROMPT_TOOLKIT_NO_CPR="1",
    )
    server = self._start(stdin=slave, stdout=slave)
    self._read_terminal_until(master, "[输入]")
    os.write(master, "等待取消\r".encode("utf-8"))
    self.assertEqual(self._read_line(server.stderr), "等待取消")
    self._read_terminal_until(master, "[lota] 正在回复")

    os.write(master, "排队消息\r".encode("utf-8"))
    self._read_terminal_until(master, "排队消息")
    os.write(master, "检查历史".encode("utf-8"))
    self._read_terminal_until(master, "检查历史")

    os.write(master, b"\x1b")
    output = self._read_terminal_until(master, "[lota] 排队消息")
    self.assertIn("替身回合已结束", output)
    self.assertIn("[lota] 已取消当前任务", output)

    os.write(master, b"\r")
    self._read_terminal_until(master, "[lota] 检查历史")


  @requires_web
  def test_web_queues_during_turn_and_closes_on_exit(self):
    """网页可在当前回合未完成时提交下一条，退出时关闭监听。"""
    self.server_command.append("--web")
    (self.workdir / ".env").write_text(
      "LOTA_WEB_PASSWORD=测试密码\n", encoding="utf-8",
    )
    server = self._start()
    port = int((self.workdir / "web.port").read_text())
    client = HTTPConnection("localhost", port, timeout=3)
    self.addCleanup(client.close)
    client.request("GET", "/")
    page = client.getresponse()
    self.assertEqual(page.status, 200)
    html = page.read().decode()
    self.assertIn('type="password"', html)
    self.assertNotIn("测试密码", html)

    headers = {"Content-Type": "application/json"}
    client.request(
      "POST", "/login", json.dumps({"password": "测试密码"}), headers,
    )
    login = client.getresponse()
    self.assertEqual(login.status, 204)
    headers["Cookie"] = login.getheader("Set-Cookie").split(";", 1)[0]
    login.read()
    client.request("GET", "/", headers=headers)
    page = client.getresponse()
    self.assertEqual(page.status, 200)
    self.assertIn('data-authenticated="true"', page.read().decode())

    client.request(
      "POST", "/messages", json.dumps({"text": "等待放行"}), headers,
    )
    result = client.getresponse()
    self.assertEqual(result.status, 202)
    first_id = json.load(result)["request_id"]
    self.assertEqual(self._read_line(server.stderr), "等待放行")
    client.request("GET", f"/messages/{first_id}", headers=headers)
    result = client.getresponse()
    self.assertEqual(result.status, 200)
    self.assertEqual(json.load(result), {"status": "pending"})

    client.request(
      "POST", "/messages", json.dumps({"text": "  第二条  "}), headers,
    )
    result = client.getresponse()
    self.assertEqual(result.status, 202)
    second_id = json.load(result)["request_id"]
    self.assertNotEqual(first_id, second_id)
    client.request("GET", f"/messages/{second_id}", headers=headers)
    result = client.getresponse()
    self.assertEqual(result.status, 200)
    self.assertEqual(json.load(result), {"status": "pending"})
    self.assertEqual(result.getheader("Cache-Control"), "no-store")
    server.stdin.write("\n")
    server.stdin.flush()
    self._read_terminal_until(server.stdout.fileno(), "[lota] 第二条")
    client.request("GET", f"/messages/{first_id}", headers=headers)
    result = client.getresponse()
    self.assertEqual(result.status, 200)
    self.assertEqual(json.load(result), {"status": "done", "reply": "等待放行"})
    client.close()
    self._stop(server)
    self.assertEqual(server.returncode, 0)
    with (
      socket.create_server(("127.0.0.1", port)),
      socket.create_server(("::1", port), family=socket.AF_INET6),
    ):
      pass


  @requires_web
  def test_web_listens_only_on_loopback_and_requires_login(self):
    """网页只监听 IPv4 和 IPv6 回环地址，仍要求登录。"""
    from fastapi.testclient import TestClient
    from lota.inputs import web

    with (
      patch.object(web, "WEB_PORT", 0),
      web.open_web_server(Queue(), password="测试密码") as (server, listeners),
      TestClient(server.config.app, base_url="http://localhost") as client,
    ):
      ipv4, ipv6 = listeners
      port = ipv4.getsockname()[1]
      self.assertEqual(ipv4.getsockname(), ("127.0.0.1", port))
      self.assertEqual(ipv6.getsockname()[:2], ("::1", port))
      self.assertEqual(client.get("/").status_code, 200)
      prompt = {"text": "网页输入"}
      self.assertEqual(client.post("/messages", json=prompt).status_code, 401)
      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      self.assertEqual(client.post("/messages", json=prompt).status_code, 202)


  @requires_web
  def test_web_rejects_messages_when_queue_is_full(self):
    """网页队列满时返回 429，不丢弃已入队的消息。"""
    from fastapi.testclient import TestClient
    from lota.inputs.web import build_web_app

    messages = Queue(maxsize=MAX_PENDING_MESSAGES)
    app = build_web_app(messages, 128, password="测试密码")
    with TestClient(app) as client:
      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      for index in range(MAX_PENDING_MESSAGES):
        response = client.post("/messages", json={"text": str(index)})
        self.assertEqual(response.status_code, 202)
      response = client.post("/messages", json={"text": "不应入队"})
      self.assertEqual(response.status_code, 429)
    self.assertEqual(
      [messages.get_nowait().text for _ in range(MAX_PENDING_MESSAGES)],
      [str(index) for index in range(MAX_PENDING_MESSAGES)],
    )


  def test_interrupt_while_idle_exits(self):
    """空闲时按 Ctrl+C 退出，不留下新的输入框。"""
    server, master = self._start_terminal()
    os.write(master, b"\x03")
    server.wait(timeout=5)

    output = bytearray()
    while select.select([master], [], [], 0)[0]:
      output.extend(os.read(master, 4096))
    self.assertNotIn("[输入]".encode("utf-8"), output)
    self.assertEqual(server.returncode, 0)


  def test_runs_due_job_while_idle(self):
    """即使没有发送文字，后台也会执行到期任务并显示回复。"""
    self.env["LOTA_TEST_CRON"] = "1"
    result = self._run_server()
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("[lota] 定时任务", result.stdout)


  def test_runs_saved_job_after_server_restarts(self):
    """第一次启动只登记，第二次启动自动执行并显示回复。"""
    self.env["LOTA_TEST_CRON"] = "seed"
    self._stop(self._start())
    self.assertTrue((self.workdir / ".cron.json").is_file())

    del self.env["LOTA_TEST_CRON"]
    result = self._run_server()
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("[lota] 定时任务", result.stdout)


  def test_collects_due_job_during_turn(self):
    """当前回合尚未结束时检查到期任务，等回合结束后再执行。"""
    server, master = self._start_terminal()
    os.write(master, "等待定时检查\r".encode("utf-8"))
    output = self._read_terminal_until(master, "[lota] 定时任务")
    self.assertIn("[lota] 等待定时检查", output)
    server.wait(timeout=5)
    self.assertEqual(server.returncode, 0)


  def test_terminal_does_not_wait_for_cron_check(self):
    """定时检查未放行时，终端仍能接收并回复消息。"""
    self.env["LOTA_TEST_CRON"] = "blocked_cron"
    _, master = self._start_terminal()
    os.write(master, "放行定时检查\r".encode("utf-8"))
    self._read_terminal_until(master, "[lota] 放行定时检查")


class InputQueueTest(unittest.TestCase):
  """验证终端消息入队时带有来源标记。"""

  def test_terminal_message_has_terminal_type(self):
    """模拟终端送来一行文字，验证键盘来源标记。"""
    messages = Queue()
    with patch.object(terminal, "PromptSession") as session:
      session.return_value.prompt_async = AsyncMock(
        side_effect=[" ", " keyboard ", EOFError],
      )
      session.return_value.app.layout.container = terminal.Window()
      terminal.collect_terminal(
        messages, Event(), Mock(), terminal.ReplyStream(),
      )
    self.assertEqual(
      messages.get_nowait(), InputMessage("keyboard", MsgType.TERMINAL),
    )
    self.assertTrue(messages.empty())


class ReplyStreamTest(unittest.TestCase):
  """检查动态预览和终端历史之间的交接。"""

  def test_preview_commits_complete_lines_and_flushes_tail_once(self):
    """行尾片段只在预览区更新，换行或结束后再写入历史。"""
    stream = terminal.ReplyStream()
    with redirect_stdout(StringIO()) as output, patch.dict(os.environ, {
      "NO_COLOR": "1", "TERM": "dumb",
    }):
      line = "项目目录：" + "文件夹" * 23 + "（浏览器）"
      stream.write(line[:-2])
      stream.write(line[-2:])
      self.assertEqual(output.getvalue(), "")
      self.assertEqual(
        fragment_list_to_text(stream.preview()), f"[lota] {line}",
      )

      stream.write("\n第二行\n末")
      self.assertEqual(output.getvalue(), f"\n[lota] {line}\n第二行\n")
      self.assertEqual(fragment_list_to_text(stream.preview()), "末")
      stream.write("尾")
      stream.finish()
      stream.finish()
      self.assertEqual(stream.preview(), [])
      self.assertFalse(stream.active)
      self.assertEqual(output.getvalue(), f"\n[lota] {line}\n第二行\n末尾\n\n")


class TurnTest(unittest.IsolatedAsyncioTestCase):
  """离线验证工具、对话历史和文字回复。"""

  def setUp(self):
    """把工具和记忆目录放在测试专用工作区。"""
    root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
    self.workdir = root / "workspace"
    self.workdir.mkdir()
    self.enterContext(patch.object(workspace, "WORKDIR", self.workdir))
    self.enterContext(patch("builtins.print"))
    self.display = self.enterContext(patch.object(terminal, "print_reply"))
    self.display_input = self.enterContext(patch.object(terminal, "print_input"))


  async def test_turn_uses_agent_tools_and_keeps_history(self):
    """执行真实的工作区文件工具，并把结果保留到下一轮。"""
    (self.workdir / "demo.txt").write_text("测试内容", encoding="utf-8")
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[{
        "name": "read_file", "args": {"path": "demo.txt"}, "id": "read",
      }]),
      AIMessage(content="读到了"),
      AIMessage(content="是测试内容"),
    ])
    run_turn = build_run_turn(build_agent(model, CronScheduler()))

    self.assertEqual(await run_turn("读一下 demo.txt"), "读到了")
    self.assertEqual(await run_turn("刚才读到了什么？"), "是测试内容")
    context = model.calls[-1]
    self.assertIn("你叫lota", context[0].text)
    self.assertIsInstance(context[3], ToolMessage)
    self.assertEqual(context[3].text, "测试内容")
    self.assertEqual(context[4].text, "读到了")
    self.assertEqual(context[-1].text, "刚才读到了什么？")


  async def test_streams_only_model_text_and_returns_complete_web_reply(self):
    """终端即时显示正文且不重复，网页和下一轮拿到完整回复。"""
    answer = AIMessage(content="你好")
    reply = Future()
    display = terminal.ReplyStream()

    async def stream(state, *, stream_mode):
      yield "values", state
      if state["messages"][-1].text == "继续":
        return
      metadata = {"langgraph_node": "model"}
      yield "messages", (
        AIMessageChunk(content="内部摘要"),
        {"langgraph_node": "context_compact.before_model"},
      )
      yield "messages", (AIMessageChunk(content=""), metadata)
      yield "messages", (AIMessageChunk(content="你"), metadata)
      self.assertEqual(fragment_list_to_text(display.preview()), "[lota] 你")
      self.assertFalse(reply.done())
      yield "messages", (AIMessageChunk(content="好"), metadata)
      yield "values", {"messages": [*state["messages"], answer]}

    agent = Mock(astream=Mock(side_effect=stream))
    run_turn = build_run_turn(agent, display)
    with redirect_stdout(StringIO()) as output:
      await _reply(run_turn, InputMessage("问好", MsgType.WEB, reply))

    self.assertEqual(output.getvalue().count("你好"), 1)
    self.assertEqual(display.preview(), [])
    self.display.assert_not_called()
    self.assertEqual(reply.result(timeout=0), "你好")
    await run_turn("继续")
    messages = agent.astream.call_args.args[0]["messages"]
    self.assertEqual(messages[-2], answer)


  async def test_model_limit_keeps_history_and_resets_next_turn(self):
    """模型超限时保留工具结果，下一轮重新计数。"""
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[{
        "name": "list_crons", "args": {}, "id": "list",
      }]),
      AIMessage(content="已继续"),
    ])
    with patch("lota.agent.MAX_MODEL_CALLS", 1):
      run_turn = build_run_turn(build_agent(model, CronScheduler()))

    self.assertIn("limit", await run_turn("查看计划"))
    self.assertEqual(len(model.calls), 1)
    self.assertEqual(await run_turn("继续"), "已继续")
    self.assertTrue(any(
      isinstance(item, ToolMessage) and item.tool_call_id == "list"
      for item in model.calls[-1]
    ))


  async def test_tool_limit_stops_before_extra_write(self):
    """同一轮跨批次累计工具次数，超限请求不写入文件。"""
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[{
        "name": "write_file", "id": name,
        "args": {"path": name, "content": "test"},
      }])
      for name in ("first.txt", "second.txt")
    ] + [AIMessage(content="完成")])
    with patch("lota.agent.MAX_TOOL_CALLS", 1):
      run_turn = build_run_turn(build_agent(model, CronScheduler()))

    self.assertIn("limit", await run_turn("写两个文件"))
    self.assertTrue((self.workdir / "first.txt").exists())
    self.assertFalse((self.workdir / "second.txt").exists())
    self.assertEqual(len(model.calls), 2)


  async def test_stream_ends_before_tools_and_restarts_with_label(self):
    """工具前的文字与工具后的回答各自显示一次标签。"""
    display = terminal.ReplyStream()
    request = AIMessage(content="先看看", tool_calls=[
      {"name": "list_crons", "args": {}, "id": "list"},
    ])
    result = ToolMessage(content="无", tool_call_id="list")

    async def stream(state, *, stream_mode):
      metadata = {"langgraph_node": "model"}
      yield "messages", (AIMessageChunk(content="先看看"), metadata)
      yield "values", {"messages": [request]}
      self.assertFalse(display.active)
      yield "values", {"messages": [request, result]}
      yield "messages", (AIMessageChunk(content="没有计划"), metadata)
      yield "values", {"messages": [request, result, AIMessage(content="没有计划")]}

    run_turn = build_run_turn(Mock(astream=stream), display)
    with redirect_stdout(StringIO()) as output:
      self.assertEqual(await run_turn("查看计划"), "没有计划")
    self.assertEqual(output.getvalue().count("[lota]"), 2)
    self.assertFalse(display.active)


  async def test_timeout_finishes_partial_line_before_notice(self):
    """超时保留已显示的片段，清空预览后再打印超时提示。"""
    display = terminal.ReplyStream()

    async def stream(state, *, stream_mode):
      chunk = AIMessageChunk(content="未完成")
      yield "messages", (chunk, {"langgraph_node": "model"})
      await asyncio.sleep(0)

    run_turn = build_run_turn(Mock(astream=stream), display)
    with (
      patch("lota.main.TURN_TIMEOUT_SECONDS", 0),
      redirect_stdout(StringIO()) as output,
    ):
      reply = await run_turn("等待")

    self.assertIn("超时", reply)
    self.assertEqual(output.getvalue().count("未完成"), 1)
    self.assertFalse(display.active)
    self.display.assert_called_once_with(reply)


  async def test_timeout_before_first_state_keeps_query(self):
    """首个状态返回前超时也保留用户请求和超时提示。"""
    async def stream(state, *, stream_mode):
      await asyncio.sleep(0)
      yield "values", state

    agent = Mock(astream=Mock(side_effect=stream))
    run_turn = build_run_turn(agent)
    with patch("lota.main.TURN_TIMEOUT_SECONDS", 0):
      reply = await run_turn("等待")

    self.assertIn("超时", reply)
    self.assertEqual(await run_turn("继续"), "继续")
    messages = agent.astream.call_args.args[0]["messages"]
    self.assertEqual([item.text for item in messages], ["等待", reply, "继续"])


  async def test_timeout_keeps_progress_and_pairs_pending_calls(self):
    """保留最新状态中的工具结果，只补齐没有结果的调用。"""
    request = AIMessage(content="", tool_calls=[
      {"name": "list_crons", "args": {}, "id": call_id}
      for call_id in ("done", "pending", "queued")
    ])
    result = ToolMessage(content="计划列表", tool_call_id="done")

    async def stream(state, *, stream_mode):
      yield "values", state
      if state["messages"][-1].text == "查看计划":
        yield "values", {"messages": [*state["messages"], request, result]}
        await asyncio.sleep(0)

    agent = Mock(astream=Mock(side_effect=stream))
    run_turn = build_run_turn(agent)
    with patch("lota.main.TURN_TIMEOUT_SECONDS", 0):
      reply = await run_turn("查看计划")

    self.assertIn("超时", reply)
    self.display.assert_called_once_with(reply)
    await run_turn("继续")
    messages = agent.astream.call_args.args[0]["messages"]
    self.assertEqual(messages[1:3], [request, result])
    pending, queued, notice, query = messages[3:]
    self.assertEqual(
      [pending.tool_call_id, queued.tool_call_id], ["pending", "queued"],
    )
    for item in (pending, queued):
      self.assertEqual(item.name, "list_crons")
      self.assertEqual(item.status, "error")
      self.assertIn("结果未知", item.text)
    self.assertIsInstance(notice, AIMessage)
    self.assertEqual((notice.text, query.text), (reply, "继续"))


  async def test_inner_timeout_propagates(self):
    """模型自己的超时不应被误报为整轮超时。"""
    agent = Mock(astream=Mock(side_effect=TimeoutError("模型超时")))
    with self.assertRaisesRegex(TimeoutError, "模型超时"):
      await build_run_turn(agent)("测试")


  async def test_turn_failure_does_not_stop_later_replies(self):
    """模型出错后，下一轮仍能在终端显示文字回复。"""
    async def stream(state, *, stream_mode):
      if state["messages"][-1].text == "第一条":
        raise RuntimeError("模型错误")
      yield "values", {"messages": [AIMessage(content="回复 2")]}

    run_turn = build_run_turn(Mock(astream=stream))
    with patch("builtins.print") as output:
      for message in ["第一条", "第二条"]:
        await _reply(run_turn, InputMessage(message, MsgType.TERMINAL))

    self.display_input.assert_not_called()
    self.display.assert_called_once_with("回复 2")
    output.assert_called_once_with("[lota] 对话失败：RuntimeError", flush=True)


  async def test_input_labels_do_not_change_model_input(self):
    """非终端输入按来源显示标签，模型仍只收到原文。"""
    for source, label in (
      (MsgType.CRON, "[定时]"),
      (MsgType.WEB, "[网页]"),
    ):
      with self.subTest(source=source):
        self.display_input.reset_mock()
        run_turn = AsyncMock(return_value="")
        await _reply(run_turn, InputMessage("测试输入", source))

        self.display_input.assert_called_once_with(label, "测试输入")
        run_turn.assert_awaited_once_with("测试输入")


  async def test_mcp_failure_displays_code_and_message(self):
    """在终端显示 MCP 错误码和原因。"""
    error = McpError(ErrorData(code=408, message="Request timed out"))
    with patch("builtins.print") as output:
      await _reply(
        AsyncMock(side_effect=error), InputMessage("检查浏览器", MsgType.TERMINAL),
      )

    output.assert_called_once_with(
      "[mcp] 对话失败（408）：'Request timed out'", flush=True,
    )


  async def test_cancelled_turn_resolves_pending_web_reply(self):
    """取消网页发起的回合时，结束网页等待。"""
    reply = Future()
    await _reply(
      AsyncMock(side_effect=asyncio.CancelledError),
      InputMessage("网页输入", MsgType.WEB, reply),
    )

    self.assertIsNone(reply.result(timeout=0))
    self.display.assert_called_once_with("已取消当前任务", label_color="red")


  async def test_service_cancellation_propagates(self):
    """主任务被取消时不会当成普通的 Esc 回合取消。"""
    started = asyncio.Event()

    async def run_turn(_query):
      """通知测试已开始等待模型回复。"""
      started.set()
      await asyncio.Future()

    task = asyncio.create_task(_reply(
      run_turn, InputMessage("等待回复", MsgType.TERMINAL),
    ))
    await started.wait()
    task.cancel()
    with self.assertRaises(asyncio.CancelledError):
      await task


  @requires_web
  async def test_web_turn_reports_failure_and_empty_reply(self):
    """模型失败时通知对应网页；没有文字也结束等待。"""
    from fastapi.testclient import TestClient
    from lota.inputs.web import build_web_app

    messages = Queue()
    run_turn = AsyncMock(side_effect=[RuntimeError("模型错误"), ""])
    app = build_web_app(messages, 128, password="测试密码")
    with TestClient(app, base_url="http://localhost") as client:
      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      failed = client.post("/messages", json={"text": "第一条"})
      empty = client.post("/messages", json={"text": "第二条"})
      self.assertEqual(failed.status_code, 202)
      self.assertEqual(empty.status_code, 202)
      failed_path = f'/messages/{failed.json()["request_id"]}'
      empty_path = f'/messages/{empty.json()["request_id"]}'
      await _reply(run_turn, messages.get_nowait())
      self.assertEqual(client.get(failed_path).json()["status"], "error")
      self.assertEqual(client.get(empty_path).json(), {"status": "pending"})
      await _reply(run_turn, messages.get_nowait())
      self.assertEqual(client.get(empty_path).json(), {
        "status": "done", "reply": "",
      })
      self.assertEqual(client.get("/messages/unknown").status_code, 404)


  @requires_web
  async def test_web_requires_password_to_submit_and_read_replies(self):
    """错误密码或无效令牌不能提交消息，也不能取得真实的回复。"""
    from fastapi.testclient import TestClient
    from lota.inputs.web import build_web_app

    messages = Queue()
    app = build_web_app(messages, 128, password="测试密码")
    prompt = {"text": "网页输入"}
    with TestClient(app, base_url="https://localhost") as client:
      denied = client.post("/login", json={"password": "错误密码"})
      self.assertEqual(denied.status_code, 401)
      self.assertNotIn("Set-Cookie", denied.headers)

      for headers in ({}, {"Cookie": "lota_session=invalid"}):
        result = client.post("/messages", json=prompt, headers=headers)
        self.assertEqual(result.status_code, 401)
      self.assertTrue(messages.empty())

      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      self.assertEqual(login.headers["Cache-Control"], "no-store")
      cookie = login.headers["Set-Cookie"]
      for attribute in (
        "HttpOnly", "Max-Age=604800", "Path=/", "SameSite=strict", "Secure",
      ):
        self.assertIn(attribute, cookie)
      result = client.post("/messages", json=prompt)
      self.assertEqual(result.status_code, 202)
      self.assertEqual(messages.qsize(), 1)
      message = messages.get_nowait()
      self.assertEqual(message.text, prompt["text"])
      message.web_reply.set_result("保密回复")

      path = f'/messages/{result.json()["request_id"]}'
      self.assertEqual(client.get(path).json(), {
        "status": "done", "reply": "保密回复",
      })
      client.cookies.clear()
      denied = client.get(path)
      self.assertEqual(denied.status_code, 401)
      self.assertNotIn("保密回复", denied.text)


  @requires_web
  async def test_web_session_expires_one_week_after_login(self):
    """刷新不会续期；换客户端、重启或到期都要重新登录。"""
    from fastapi.testclient import TestClient
    from lota.inputs import web

    messages = Queue()
    url = "http://localhost"
    app = web.build_web_app(messages, 128, password="测试密码")
    restarted_app = web.build_web_app(messages, 128, password="测试密码")
    with (
      TestClient(app, base_url=url) as client,
      TestClient(app, base_url=url) as other_client,
      TestClient(restarted_app, base_url=url) as restarted_client,
      patch.object(web, "monotonic", return_value=100) as clock,
    ):
      self.assertIn('data-authenticated="false"', client.get("/").text)
      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      self.assertNotIn("Secure", login.headers["Set-Cookie"])

      clock.return_value += 604799
      page = client.get("/")
      self.assertIn('data-authenticated="true"', page.text)
      self.assertEqual(page.headers["Cache-Control"], "no-store")
      self.assertNotIn("Set-Cookie", page.headers)
      self.assertIn('data-authenticated="false"', other_client.get("/").text)
      restarted_client.cookies.update(client.cookies)
      page = restarted_client.get("/")
      self.assertIn('data-authenticated="false"', page.text)

      clock.return_value += 1
      self.assertIn('data-authenticated="false"', client.get("/").text)
      result = client.post("/messages", json={"text": "过期请求"})
      self.assertEqual(result.status_code, 401)
      self.assertTrue(messages.empty())
