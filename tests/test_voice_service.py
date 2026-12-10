"""离线验证语音后台的本机通信和清理行为。"""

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
from http.client import HTTPConnection
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from threading import Event
from time import monotonic
from unittest.mock import AsyncMock, Mock, patch
from langchain_core.messages import AIMessage, ToolMessage
from mcp import McpError
from mcp.types import ErrorData
from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.inputs import handy, terminal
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
import signal
import sys
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from lota import main, voice
from lota.inputs import handy, terminal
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


def fake_speak(reply):
  """模拟一次可暂停的播报，并打印对话处理顺序。"""
  if reply == "放行定时检查":
    if not checking_cron.wait(3):
      raise AssertionError("定时检查没有启动")
    resume_cron.set()
  if reply == "暂停播报":
    if mode == "during_playback":
      scheduler.schedule_cron("* * * * *", "定时任务", recurring=False)
      cron_scheduled.set()
      if not cron_checked.wait(3):
        raise AssertionError("播报期间没有检查到期任务")
    print("等待放行", file=sys.__stderr__, flush=True)
    if sys.stdin.isatty():
      signal.pause()
    else:
      sys.stdin.readline()
  print(f"播报：{reply}", file=sys.__stderr__, flush=True)
  if reply in {"最后一条", "定时任务", "接收期间到期"}:
    raise KeyboardInterrupt


real_receive = handy._receive


def slow_receive(connection, messages):
  """收到连接后停住，直到另一个线程查到刚登记的任务。"""
  scheduler.schedule_cron("* * * * *", "接收期间到期", recurring=False)
  cron_scheduled.set()
  if not cron_checked.wait(3):
    raise AssertionError("等待语音时没有检查定时任务")
  real_receive(connection, messages)


def build_scheduler(path):
  """用服务实际传入的路径初始化调度器。"""
  global scheduler
  scheduler = ObservedScheduler(path)
  if mode in {"1", "seed"}:
    scheduler.schedule_cron("* * * * *", "定时任务", recurring=False)
  return scheduler


if mode == "blocked_voice":
  handy._receive = slow_receive
if os.getenv("LOTA_TEST_TERMINAL") != "1":
  # 播报测试保留输入管道传递放行信号，单独替换终端输入。
  terminal.collect_terminal = lambda messages, stop, on_escape: stop.wait()


async def fake_turn(state):
  """模拟一个等待取消的回合，并检查它未留到后续历史里。"""
  text = state["messages"][-1].text
  if text == "等待取消":
    print(text, file=sys.__stderr__, flush=True)
    try:
      await asyncio.Future()
    finally:
      print("替身回合已结束", flush=True)
  if text == "检查历史":
    assert all(message.text != "等待取消" for message in state["messages"])
  return state


agent = Mock(ainvoke=AsyncMock(side_effect=fake_turn))
mcp_name = os.getenv("LOTA_TEST_MCP")
mcp_tools = [SimpleNamespace(name=mcp_name)] if mcp_name else []


def load_workspace_tools(path, sessions):
  """确认语音服务从工作目录加载 MCP 配置。"""
  assert path == Path.cwd() / "mcp.json", path
  return mcp_tools


web_patch = nullcontext()
if "--web" in sys.argv:
  from lota.inputs import web

  create_server = web.socket.create_server

  def create_test_server(address, **options):
    """把系统分配的端口写到临时工作目录，供 HTTP 测试连接。"""
    listener = create_server(address, **options)
    Path("web.port").write_text(str(listener.getsockname()[1]))
    return listener

  web.WEB_ADDRESS = (web.WEB_ADDRESS[0], 0)
  web_patch = patch.object(web.socket, "create_server", create_test_server)

with (
  web_patch,
  patch.object(main, "build_agent", return_value=agent),
  patch.object(main, "build_model"),
  patch.object(main, "load_tools", side_effect=load_workspace_tools),
  patch.object(main, "CronScheduler", side_effect=build_scheduler),
  patch.object(voice, "speak", fake_speak),
  patch.object(main, "find_spec", side_effect=lambda name: (
    object() if name in {"mlx_audio", "sounddevice"} else find_spec(name)
  )),
):
  main.main()
'''


class VoiceServiceTest(unittest.TestCase):
  """用真实 socket 和替身模型、播报验证后台行为。"""

  def setUp(self):
    """为每个测试准备独立的短路径，避免超过 Unix socket 路径限制。"""
    home = tempfile.TemporaryDirectory(prefix="lota-", dir="/tmp")
    self.addCleanup(home.cleanup)
    self.workdir = Path(home.name) / "workspace"
    self.workdir.mkdir()
    source_dir = str(Path(__file__).resolve().parents[1])
    python_path = os.environ.get("PYTHONPATH")
    self.env = os.environ | {
      "HOME": home.name,
      "PYTHONPATH": os.pathsep.join(filter(None, (source_dir, python_path))),
    }
    self.path = Path(home.name) / "Library/Application Support/lota/voice.sock"
    self.server_command = [
      sys.executable, "-c", FAKE_SERVER, "--handy", "--speak",
    ]


  def _forward(self, message):
    """像 Handy 一样把转写放进钩子的标准输入。"""
    return subprocess.run(
      [sys.executable, "-c", (
        "from lota.inputs.handy import forward_transcription; "
        "forward_transcription()"
      )],
      input=message, env=self.env, capture_output=True,
      text=True, encoding="utf-8", timeout=5,
    )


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
    """读取伪终端，忽略颜色和光标控制码，直到出现预期文字。"""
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


  def test_accepts_chinese_from_socket(self):
    """验证中文转写和钩子报错，退出时清理 socket。"""
    server = self._start()
    self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
    result = self._forward("你好\n测试语音")
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertFalse(result.stdout or result.stderr)
    self.assertEqual(self._read_line(server.stderr), "播报：你好")

    self._stop(server)
    self.assertFalse(self.path.exists())
    result = self._forward("你好")
    self.assertEqual((result.returncode, result.stdout), (0, ""))
    self.assertIn("语音后台未运行", result.stderr)


  def test_terminal_preserves_draft_when_voice_reply_arrives(self):
    """显示语音回复时保留中文草稿和光标，退出后还原终端。"""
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
    self.assertFalse(self._forward("语音输入").stderr)
    self._read_terminal_until(master, "[lota] 语音输入")
    self.assertEqual(self._read_line(server.stderr), "播报：语音输入")

    os.write(master, "输\r".encode("utf-8"))
    self._read_terminal_until(master, "[lota] 键盘输入")
    self.assertEqual(self._read_line(server.stderr), "播报：键盘输入")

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

    os.write(master, "检查历史".encode("utf-8"))
    self._read_terminal_until(master, "检查历史")
    self.assertFalse(self._forward("排队消息").stderr)

    os.write(master, b"\x1b")
    output = self._read_terminal_until(master, "[lota] 已取消当前任务")
    self.assertIn("替身回合已结束", output)
    self.assertEqual(self._read_line(server.stderr), "播报：排队消息")

    os.write(master, b"\r")
    self._read_terminal_until(master, "[lota] 检查历史")
    self.assertEqual(self._read_line(server.stderr), "播报：检查历史")


  @requires_web
  def test_web_queues_during_playback_and_closes_on_exit(self):
    """网页在播报前拿到回复，播报期间仍可提交下一条。"""
    self.server_command.append("--web")
    (self.workdir / ".env").write_text(
      "LOTA_WEB_PASSWORD=测试密码\n", encoding="utf-8",
    )
    server = self._start()
    port = int((self.workdir / "web.port").read_text())
    client = HTTPConnection("::1", port, timeout=3)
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
      "POST", "/messages", json.dumps({"text": "暂停播报"}), headers,
    )
    result = client.getresponse()
    self.assertEqual(result.status, 202)
    first_id = json.load(result)["request_id"]
    self.assertEqual(self._read_line(server.stderr), "等待放行")
    client.request("GET", f"/messages/{first_id}", headers=headers)
    result = client.getresponse()
    self.assertEqual(result.status, 200)
    self.assertEqual(json.load(result), {"status": "done", "reply": "暂停播报"})

    client.request(
      "POST", "/messages", json.dumps({"text": "  最后一条  "}), headers,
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
    client.close()

    output, playback = server.communicate(input="\n", timeout=5)
    self.assertEqual(server.returncode, 0, playback)
    self.assertIn("[lota] 最后一条", output)
    self.assertEqual(playback.splitlines(), ["播报：暂停播报", "播报：最后一条"])
    with socket.create_server(
      (client.host, client.port), family=socket.AF_INET6,
    ):
      pass


  @requires_web
  def test_web_listens_only_on_ipv6_and_requires_login(self):
    """网页只接受 IPv6 连接，仍禁止未登录者提交消息。"""
    from fastapi.testclient import TestClient
    from lota.inputs import web

    with (
      patch.object(web, "WEB_ADDRESS", (web.WEB_ADDRESS[0], 0)),
      web.open_web_server(Queue(), password="测试密码") as (server, listener),
      TestClient(server.config.app, base_url="http://[2001:db8::1]") as client,
    ):
      self.assertEqual(listener.getsockname()[0], "::")
      self.assertEqual(
        listener.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY), 1,
      )
      self.assertEqual(client.get("/").status_code, 200)
      prompt = {"text": "网页输入"}
      self.assertEqual(client.post("/messages", json=prompt).status_code, 401)
      login = client.post("/login", json={"password": "测试密码"})
      self.assertEqual(login.status_code, 204)
      self.assertEqual(client.post("/messages", json=prompt).status_code, 202)


  def test_refuses_second_server(self):
    """重复启动不会替换原有后台的 socket。"""
    self._start()
    result = self._run_server()
    self.assertEqual(result.returncode, 1)
    self.assertIn("已在运行", result.stderr)
    self.assertFalse(self._forward("仍能接收").stderr)


  def test_recovers_after_forced_exit(self):
    """异常退出留下 socket 时，下次启动可以恢复。"""
    server = self._start()
    server.kill()
    self._stop(server)
    self.assertTrue(self.path.is_socket())
    self._start()
    self.assertFalse(self._forward("恢复后接收").stderr)


  def test_accepts_existing_directory_under_private_home(self):
    """私有用户目录内已存在的 socket 目录无需调整权限。"""
    self.path.parent.mkdir(parents=True)
    self.path.parent.chmod(0o755)
    self._start()
    result = self._forward("你好")
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertFalse(result.stdout or result.stderr)


  def test_rejects_empty_and_oversized_messages(self):
    """发送端在连接之前就拒绝空白或过大的消息。"""
    cases = [(" \n", "不能为空"), ("你" * 6_000, "不能超过")]
    for message, error in cases:
      with self.subTest(error=error):
        result = self._forward(message)
        self.assertEqual((result.returncode, result.stdout), (0, ""))
        self.assertIn(error, result.stderr)


  def test_rejects_invalid_utf8_without_stopping_server(self):
    """绕过发送命令的乱码不会收到回执，也不会使后台退出。"""
    self._start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
      client.settimeout(2)
      client.connect(str(self.path))
      client.sendall(b"\xff")
      client.shutdown(socket.SHUT_WR)
      self.assertEqual(client.recv(16), b"")
    self.assertFalse(self._forward("下一条正常消息").stderr)


  def test_times_out_without_acknowledgement(self):
    """连接有人监听但迟迟没有回执时，不无限等待。"""
    self.path.parent.mkdir(mode=0o700, parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
      listener.bind(str(self.path))
      listener.listen()
      result = self._forward("你好")
    self.assertEqual((result.returncode, result.stdout), (0, ""))
    self.assertIn("回执超时", result.stderr)


  def test_acknowledges_and_queues_messages_while_speaking(self):
    """播报时仍可确认入队；队满拒绝，之后按顺序播报。"""
    server = self._start()
    self.assertFalse(self._forward("暂停播报").stderr)
    self.assertEqual(self._read_line(server.stderr), "等待放行")

    queued = [f"等待 {i}" for i in range(MAX_PENDING_MESSAGES - 1)]
    queued.append("最后一条")
    for message in queued:
      result = self._forward(message)
      self.assertEqual(result.returncode, 0, result.stderr)
      self.assertFalse(result.stdout or result.stderr)
    result = self._forward("不应播报")
    self.assertEqual((result.returncode, result.stdout), (0, ""))
    self.assertIn("队列已满", result.stderr)

    output, playback = server.communicate(input="\n", timeout=5)
    messages = ["暂停播报", *queued]
    self.assertEqual(
      output,
      "".join(
        f"[语音] {message}\n\n[lota] {message}\n\n" for message in messages
      ),
    )
    self.assertEqual(
      playback.splitlines(), [f"播报：{message}" for message in messages],
    )


  def test_interrupt_stops_only_current_playback(self):
    """播报中按 Ctrl+C，保留文字并继续处理已入队的消息。"""
    server = self._start()
    self.assertFalse(self._forward("暂停播报").stderr)
    self.assertEqual(self._read_line(server.stderr), "等待放行")
    self.assertFalse(self._forward("最后一条").stderr)

    server.send_signal(signal.SIGINT)
    self.assertEqual(self._read_line(server.stderr), "播报：最后一条")
    output, _ = server.communicate(timeout=5)
    self.assertEqual(server.returncode, 0)
    self.assertIn("[lota] 暂停播报", output)
    self.assertIn("[voice] 已停止播报", output)


  def test_terminal_interrupt_preserves_draft_during_playback(self):
    """播报时按 Ctrl+C 只停播报，已有草稿仍能发送。"""
    server, master = self._start_terminal()
    self.assertFalse(self._forward("暂停播报").stderr)
    self.assertEqual(self._read_line(server.stderr), "等待放行")
    os.write(master, "继续输入".encode("utf-8"))
    self._read_terminal_until(master, "继续输入")

    os.write(master, b"\x03")
    self._read_terminal_until(master, "[voice] 已停止播报")
    os.write(master, b"\r")
    self.assertEqual(self._read_line(server.stderr), "播报：继续输入")


  def test_interrupt_while_idle_exits(self):
    """空闲时按 Ctrl+C 退出并清理 socket，不留下新的输入框。"""
    server, master = self._start_terminal()
    os.write(master, b"\x03")
    server.wait(timeout=5)

    output = bytearray()
    while select.select([master], [], [], 0)[0]:
      output.extend(os.read(master, 4096))
    self.assertNotIn("[输入]".encode("utf-8"), output)
    self.assertEqual(server.returncode, 0)
    self.assertFalse(self.path.exists())


  def test_runs_due_job_without_voice_input(self):
    """即使没有发送文字，后台也会执行并播报到期任务。"""
    self.env["LOTA_TEST_CRON"] = "1"
    result = self._run_server()
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("播报：定时任务", result.stderr)


  def test_runs_saved_job_after_server_restarts(self):
    """第一次启动只登记，第二次启动自动执行并播报。"""
    self.env["LOTA_TEST_CRON"] = "seed"
    self._stop(self._start())
    self.assertTrue((self.workdir / ".cron.json").is_file())

    del self.env["LOTA_TEST_CRON"]
    result = self._run_server()
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("播报：定时任务", result.stderr)


  def test_collects_due_job_while_playing_voice_reply(self):
    """播报未结束就检查到期任务，等播报结束后再执行它。"""
    self.env["LOTA_TEST_CRON"] = "during_playback"
    server = self._start()
    self.assertFalse(self._forward("暂停播报").stderr)
    self.assertEqual(self._read_line(server.stderr), "等待放行")

    _, playback = server.communicate(input="\n", timeout=5)
    self.assertEqual(playback.splitlines(), ["播报：暂停播报", "播报：定时任务"])


  def test_voice_does_not_wait_for_cron_check(self):
    """定时检查未放行时仍能接收语音消息。"""
    self.env["LOTA_TEST_CRON"] = "blocked_cron"
    server = self._start()
    result = self._forward("放行定时检查")
    self.assertFalse(result.stderr, result.stderr)
    self.assertEqual(self._read_line(server.stderr), "播报：放行定时检查")


  def test_cron_check_does_not_wait_for_voice_receive(self):
    """语音连接未读完时也能检查定时任务。"""
    self.env["LOTA_TEST_CRON"] = "blocked_voice"
    server = self._start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
      client.settimeout(4)
      client.connect(str(self.path))
      self.assertEqual(self._read_line(server.stderr), "播报：接收期间到期")
    _, playback = server.communicate(timeout=5)
    self.assertEqual(server.returncode, 0, playback)


class InputQueueTest(unittest.TestCase):
  """验证终端和语音入队时带上各自的来源。"""

  def test_voice_message_has_voice_type(self):
    """用本机 socket 验证语音来源标记。"""
    messages = Queue()
    connection, client = socket.socketpair()
    with connection, client:
      client.sendall("语音输入".encode("utf-8"))
      client.shutdown(socket.SHUT_WR)
      handy._receive(connection, messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("语音输入", MsgType.VOICE),
    )


  def test_terminal_message_has_terminal_type(self):
    """模拟终端送来一行文字，验证键盘来源标记。"""
    messages = Queue()
    with patch.object(terminal, "PromptSession") as session:
      session.return_value.prompt_async = AsyncMock(
        side_effect=[" ", " keyboard ", EOFError],
      )
      terminal.collect_terminal(messages, Event(), Mock())
    self.assertEqual(
      messages.get_nowait(), InputMessage("keyboard", MsgType.TERMINAL),
    )
    self.assertTrue(messages.empty())


class VoiceTurnTest(unittest.IsolatedAsyncioTestCase):
  """离线验证语音 Agent 的工具、历史和播报。"""

  def setUp(self):
    """把工具和记忆目录放在测试专用工作区。"""
    root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
    self.workdir = root / "workspace"
    self.workdir.mkdir()
    self.enterContext(patch.object(workspace, "WORKDIR", self.workdir))
    self.enterContext(patch("builtins.print"))
    self.display = self.enterContext(patch.object(terminal, "print_reply"))
    self.display_input = self.enterContext(patch.object(terminal, "print_input"))


  async def test_voice_turn_uses_agent_tools_and_keeps_history(self):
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


  async def test_turn_or_playback_failure_does_not_stop_later_replies(self):
    """无论模型还是播放器失败，下一轮仍能播报。"""
    run_turn = AsyncMock(
      side_effect=[RuntimeError("模型错误"), "回复 2", "回复 3"],
    )
    speak = Mock(side_effect=[OSError("声卡错误"), None])
    with patch("builtins.print") as output:
      for message in ["第一条", "第二条", "第三条"]:
        await _reply(run_turn, InputMessage(message, MsgType.VOICE), speak)

    self.assertEqual([call.args for call in speak.call_args_list], [
      ("回复 2",), ("回复 3",),
    ])
    self.display_input.assert_any_call("[语音]", "第一条")
    self.display.assert_any_call("回复 2")
    output.assert_any_call("[voice] 对话失败：RuntimeError", flush=True)
    output.assert_any_call("[voice] 播报失败：声卡错误", flush=True)


  async def test_input_labels_do_not_change_model_input(self):
    """非终端输入按来源显示标签，模型仍只收到原文。"""
    for source, label in (
      (MsgType.VOICE, "[语音]"),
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
