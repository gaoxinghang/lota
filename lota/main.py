"""接收终端、网页、Handy 转写和定时消息，按顺序对话并播报。"""

import asyncio
import fcntl
import os
import signal
import socket
import stat
import sys
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from queue import Empty, Full, Queue
from select import select
from threading import Event, Thread
from types import FrameType
from typing import Any
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from uvicorn import Config, Server
from lota import workspace
from lota.agent import build_agent
from lota.messages import MsgType, QueuedMessage
from lota.model import build_model
from lota.tools.cron import CronScheduler
from lota.tools.mcp import load_tools
from lota.voice import speak
from lota.web import build_web_app


ACK = b"OK\n"
BUSY = b"BUSY\n"
INPUT_PROMPT = "[输入] "
MAX_MESSAGE_BYTES = 16_384
MAX_PENDING_MESSAGES = 8
TIMEOUT_SECONDS = 1
CRON_POLL_SECONDS = 1
WEB_ADDRESS = ("127.0.0.1", 8765)
SOCKET_PATH = Path.home() / "Library/Application Support/lota/voice.sock"


type RunTurn = Callable[[str], Coroutine[Any, Any, str]]


def build_run_turn(agent: CompiledStateGraph) -> RunTurn:
  """创建一个保留对话历史的回合函数。

  Args:
      agent: 支持异步调用的 Agent。

  Returns:
      返回最终回复的协程函数，调用方须逐轮等待。
  """
  history: list[BaseMessage] = []

  async def run_turn(query: str) -> str:
    """执行一轮，只在成功后更新历史。"""
    nonlocal history
    messages = [*history, HumanMessage(content=query)]
    result = await agent.ainvoke({"messages": messages})
    history = result["messages"]
    return history[-1].text

  return run_turn


class _PlaybackInterrupted(KeyboardInterrupt):
  """表示用户只停止当前播报。"""


def _interrupt_playback(_signum: int, _frame: FrameType | None) -> None:
  """中断播报，同时避免重复按键打断播放器清理。"""
  signal.signal(signal.SIGINT, signal.SIG_IGN)
  raise _PlaybackInterrupted


async def _reply(run_turn: RunTurn, message: QueuedMessage) -> None:
  """完成回合，回传网页结果，再播报非空回复。

  Args:
      run_turn: 执行 Agent 回合的异步函数。
      message: 本轮输入及可选的网页回传对象。
  """
  if message.source is not MsgType.TERMINAL:
    print(message.text, flush=True)

  try:
    reply = await run_turn(message.text)
  except Exception as exc:
    print(f"[voice] 对话失败：{type(exc).__name__}", flush=True)
    if message.web_reply is not None:
      message.web_reply.set_result(None)
    return

  has_reply = bool(reply.strip())
  if has_reply:
    print(f"\n[lota] {reply}\n", flush=True)
  if message.web_reply is not None:
    message.web_reply.set_result(reply)
  if not has_reply:
    return

  previous_sigint = signal.getsignal(signal.SIGINT)
  try:
    signal.signal(signal.SIGINT, _interrupt_playback)
    with redirect_stdout(StringIO()):
      speak(reply)
  except _PlaybackInterrupted:
    print("[voice] 已停止播报", flush=True)
  except Exception as exc:
    print(f"[voice] 播报失败：{exc}", flush=True)
  finally:
    signal.signal(signal.SIGINT, previous_sigint)


def _receive(
  connection: socket.socket,
  messages: Queue[QueuedMessage],
) -> None:
  """验证并尝试入队；成功或队满都立即回执。"""
  connection.settimeout(TIMEOUT_SECONDS)
  with connection.makefile("rb") as stream:
    payload = stream.read(MAX_MESSAGE_BYTES + 1)
  if len(payload) > MAX_MESSAGE_BYTES:
    return
  try:
    message = payload.decode("utf-8").strip()
  except UnicodeDecodeError:
    return
  if not message:
    return
  try:
    messages.put_nowait(QueuedMessage(message, MsgType.VOICE))
  except Full:
    connection.sendall(BUSY)
  else:
    connection.sendall(ACK)


def _collect_voice(
  listener: socket.socket,
  messages: Queue[QueuedMessage],
  stop: Event,
) -> None:
  """接收 Handy 转写，不等待定时检查。"""
  while not stop.is_set():
    try:
      connection, _ = listener.accept()
    except TimeoutError:
      continue
    with connection:
      try:
        _receive(connection, messages)
      except (TimeoutError, ConnectionError):
        continue


def _collect_cron(
  scheduler: CronScheduler,
  messages: Queue[QueuedMessage],
  stop: Event,
) -> None:
  """每秒检查定时任务，不等待语音连接。"""
  while not stop.is_set():
    scheduler.enqueue_due_jobs(datetime.now(), messages)
    stop.wait(CRON_POLL_SECONDS)


def _collect_terminal(
  fd: int,
  messages: Queue[QueuedMessage],
  stop: Event,
) -> None:
  """从交互终端读取文字，队满时提示重试。"""
  while not stop.is_set():
    ready, _, _ = select([fd], [], [], TIMEOUT_SECONDS)
    if not ready:
      continue

    # 终端默认按行交付，直接读取，不经过 Python 的文本缓冲。
    payload = os.read(fd, MAX_MESSAGE_BYTES)
    if not payload:
      return
    try:
      message = payload.decode("utf-8").strip()
    except UnicodeDecodeError:
      continue
    if not message:
      continue

    try:
      messages.put_nowait(QueuedMessage(message, MsgType.TERMINAL))
    except Full:
      print("[terminal] 队列已满，请稍后重试", file=sys.stderr, flush=True)


async def _serve(path: Path) -> None:
  """接收各来源的消息，按入队顺序完成对话和播报。"""
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

  with path.with_suffix(".lock").open("a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise RuntimeError("语音后台已在运行") from exc

    # 拿到锁后，只清理上一次异常退出遗留的 socket。
    if path.exists() or path.is_symlink():
      if not stat.S_ISSOCK(path.lstat().st_mode):
        raise FileExistsError(f"路径已被其他文件占用：{path}")
      path.unlink()

    async with AsyncExitStack() as sessions:
      scheduler = CronScheduler(workspace.WORKDIR / ".cron.json")
      model = build_model()
      mcp_tools = await load_tools(workspace.WORKDIR / "mcp.json", sessions)
      agent = build_agent(model, scheduler, mcp_tools)
      run_turn = build_run_turn(agent)
      messages: Queue[QueuedMessage] = Queue(maxsize=MAX_PENDING_MESSAGES)
      web_socket = sessions.enter_context(socket.create_server(WEB_ADDRESS))
      web_server = Server(Config(
        build_web_app(messages, MAX_MESSAGE_BYTES),
        access_log=False, log_config=None, ws="none",
        timeout_graceful_shutdown=TIMEOUT_SECONDS,
      ))
      stop = Event()
      listener = sessions.enter_context(
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM),
      )
      listener.bind(str(path))
      try:
        listener.listen()
        listener.settimeout(TIMEOUT_SECONDS)
        workers = (
          Thread(
            target=web_server.run,
            kwargs={"sockets": [web_socket]},
            daemon=True,
          ),
          Thread(
            target=_collect_voice,
            args=(listener, messages, stop),
            daemon=True,
          ),
          Thread(
            target=_collect_cron,
            args=(scheduler, messages, stop),
            daemon=True,
          ),
          Thread(
            target=_collect_terminal,
            args=(sys.stdin.fileno(), messages, stop),
            daemon=True,
          ),
        )
        for worker in workers:
          worker.start()
        try:
          print("\n你好呀 我是 lota~\n", flush=True)
          while True:
            print(INPUT_PROMPT, end="", flush=True)
            while all(worker.is_alive() for worker in workers):
              try:
                message = await asyncio.to_thread(
                  messages.get, timeout=TIMEOUT_SECONDS,
                )
              except Empty:
                continue
              break
            else:
              raise RuntimeError("终端、网页、语音或定时输入线程已停止")

            await _reply(run_turn, message)
        finally:
          stop.set()
          web_server.should_exit = True
          web_worker, *other_workers = workers
          web_worker.join()
          for worker in other_workers:
            worker.join(timeout=TIMEOUT_SECONDS)
      finally:
        path.unlink()


def forward_transcription() -> None:
  """转发 Handy 从标准输入提供的转写，不往标准输出写文字。"""
  try:
    data = sys.stdin.buffer.read(MAX_MESSAGE_BYTES + 1)
    if len(data) > MAX_MESSAGE_BYTES:
      raise ValueError(f"消息不能超过 {MAX_MESSAGE_BYTES} 个 UTF-8 字节")
    if not data.decode("utf-8").strip():
      raise ValueError("消息不能为空")

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
      connection.settimeout(TIMEOUT_SECONDS)
      connection.connect(str(SOCKET_PATH))
      connection.sendall(data)
      connection.shutdown(socket.SHUT_WR)
      with connection.makefile("rb") as stream:
        response = stream.readline(len(BUSY) + 1)

    if response == BUSY:
      raise RuntimeError("语音后台队列已满，请稍后再试")
    if response != ACK:
      raise RuntimeError("语音后台未确认接收")
  except (FileNotFoundError, ConnectionRefusedError):
    print("语音后台未运行，请先启动 lota。", file=sys.stderr)
  except TimeoutError:
    print("等待语音后台回执超时。", file=sys.stderr)
  except (OSError, RuntimeError, ValueError) as exc:
    print(str(exc), file=sys.stderr)
  # 即使投递失败也正常退出，避免 Handy 回退到粘贴原始转写。


def main() -> None:
  """启动语音服务，直到在播报之外按 Ctrl-C 或发生启动错误。"""
  try:
    asyncio.run(_serve(SOCKET_PATH))
  except KeyboardInterrupt:
    return
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
  main()
