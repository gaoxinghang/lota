"""通过本机 Unix socket 接收文字，按顺序对话并播报。"""

import asyncio
import fcntl
import os
import socket
import stat
import sys
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from lota import workspace
from lota.agent import build_agent
from lota.model import build_model
from lota.tools.cron import CronScheduler
from lota.tools.mcp import MCP_CONFIG_PATH, load_tools
from lota.voice import speak


ACK = b"OK\n"
BUSY = b"BUSY\n"
MAX_MESSAGE_BYTES = 16_384
MAX_PENDING_MESSAGES = 8
TIMEOUT_SECONDS = 1
CRON_POLL_SECONDS = 1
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


async def _reply(run_turn: RunTurn, message: str) -> None:
  """完成异步回合后同步播报；本轮失败不影响下一条。"""
  print(f"\n[输入] {message}\n", flush=True)
  try:
    reply = await run_turn(message)
  except Exception as exc:
    print(f"[voice] 对话失败：{type(exc).__name__}", flush=True)
    return

  if reply.strip():
    print(f"\n[lota] {reply}\n", flush=True)
    try:
      with redirect_stdout(StringIO()):
        speak(reply)
    except Exception as exc:
      print(f"[voice] 播报失败：{exc}", flush=True)


def _receive(connection: socket.socket, messages: Queue[str]) -> None:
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
    messages.put_nowait(message)
  except Full:
    connection.sendall(BUSY)
  else:
    connection.sendall(ACK)


def _collect_voice(
  listener: socket.socket,
  messages: Queue[str],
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
  messages: Queue[str],
  stop: Event,
) -> None:
  """每秒检查定时任务，不等待语音连接。"""
  while not stop.is_set():
    scheduler.enqueue_due_jobs(datetime.now(), messages)
    stop.wait(CRON_POLL_SECONDS)


async def _serve(path: Path) -> None:
  """接收语音消息，按入队顺序完成对话和播报。"""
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
      mcp_tools = await load_tools(MCP_CONFIG_PATH, sessions)
      agent = build_agent(model, scheduler, mcp_tools)
      run_turn = build_run_turn(agent)
      messages: Queue[str] = Queue(maxsize=MAX_PENDING_MESSAGES)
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
            target=_collect_voice,
            args=(listener, messages, stop),
            daemon=True,
          ),
          Thread(
            target=_collect_cron,
            args=(scheduler, messages, stop),
            daemon=True,
          ),
        )
        for worker in workers:
          worker.start()
        try:
          print("语音后台已就绪，按 Ctrl-C 停止。", flush=True)
          while all(worker.is_alive() for worker in workers):
            try:
              message = await asyncio.to_thread(
                messages.get, timeout=TIMEOUT_SECONDS,
              )
            except Empty:
              continue
            await _reply(run_turn, message)
          raise RuntimeError("语音接收或定时检查线程已停止")
        finally:
          stop.set()
          for worker in workers:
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
  """启动语音服务，直到收到 Ctrl-C 或发生启动错误。"""
  try:
    asyncio.run(_serve(SOCKET_PATH))
  except KeyboardInterrupt:
    return
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
  main()
