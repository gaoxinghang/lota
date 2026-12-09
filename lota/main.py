"""接收终端、网页、Handy 转写和定时消息，按顺序对话并播报。"""

import asyncio
import signal
import sys
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from types import FrameType
from typing import Any
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from lota import workspace
from lota.agent import build_agent
from lota.inputs import cron, terminal, voice as voice_input, web
from lota.inputs.voice import forward_transcription as forward_transcription
from lota.messages import TIMEOUT_SECONDS, MsgType, InputMessage
from lota.model import build_model
from lota.tools.cron import CronScheduler
from lota.tools.mcp import load_tools
from lota.voice import speak


INPUT_PROMPT = "[输入] "
MAX_PENDING_MESSAGES = 8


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


async def _reply(run_turn: RunTurn, message: InputMessage) -> None:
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


async def _serve(path: Path) -> None:
  """启动四种输入，按入队顺序完成对话和播报。"""
  with voice_input.lock_voice_socket(path):
    async with AsyncExitStack() as sessions:
      scheduler = CronScheduler(workspace.WORKDIR / ".cron.json")
      model = build_model()
      mcp_tools = await load_tools(workspace.WORKDIR / "mcp.json", sessions)
      agent = build_agent(model, scheduler, mcp_tools)
      run_turn = build_run_turn(agent)

      messages: Queue[InputMessage] = Queue(maxsize=MAX_PENDING_MESSAGES)
      web_server, web_listener = sessions.enter_context(
        web.open_web_server(messages),
      )
      listener = sessions.enter_context(voice_input.open_voice_listener(path))
      stop = Event()
      workers = (
        Thread(
          target=web_server.run,
          kwargs={"sockets": [web_listener]},
          daemon=True,
        ),
        Thread(
          target=voice_input.collect_voice,
          args=(listener, messages, stop),
          daemon=True,
        ),
        Thread(
          target=cron.collect_cron,
          args=(scheduler, messages, stop),
          daemon=True,
        ),
        Thread(
          target=terminal.collect_terminal,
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
        for worker in workers:
          worker.join(timeout=TIMEOUT_SECONDS)


def main() -> None:
  """启动语音服务，直到在播报之外按 Ctrl-C 或发生启动错误。"""
  try:
    asyncio.run(_serve(voice_input.SOCKET_PATH))
  except KeyboardInterrupt:
    return
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
  main()
