"""接收终端输入和定时任务，可按需开启其他输入和语音播报。"""

import asyncio
import signal
from argparse import ArgumentParser
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from queue import Empty, Queue
from threading import Event, Thread
from types import FrameType
from typing import Any
from dotenv import dotenv_values
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from mcp import McpError
from prompt_toolkit.patch_stdout import patch_stdout
from lota import workspace
from lota.agent import build_agent
from lota.inputs import cron, terminal
from lota.messages import TIMEOUT_SECONDS, MsgType, InputMessage
from lota.model import build_model
from lota.tools.cron import CronScheduler
from lota.tools.mcp import load_tools


MAX_PENDING_MESSAGES = 8
INPUT_LABELS = {
  MsgType.VOICE: "[语音]",
  MsgType.CRON: "[定时]",
  MsgType.WEB: "[网页]",
}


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


async def _reply(
  run_turn: RunTurn,
  message: InputMessage,
  speak: Callable[[str], None] | None = None,
) -> None:
  """完成回合，回传网页结果，开启播报时播放非空回复。

  Args:
      run_turn: 执行 Agent 回合的异步函数。
      message: 本轮输入及可选的网页回传对象。
      speak: 播报函数，未开启时为 None。
  """
  if message.source is not MsgType.TERMINAL:
    terminal.print_input(INPUT_LABELS[message.source], message.text)

  try:
    reply = await run_turn(message.text)
  except asyncio.CancelledError:
    task = asyncio.current_task()
    if task is not None and task.cancelling():
      raise  # 主任务被取消时继续退出，不当成本轮被取消。
    terminal.print_reply("已取消当前任务", label_color="red")
    reply = None
  except Exception as exc:
    if isinstance(exc, McpError):
      print(
        f"[mcp] 对话失败（{exc.error.code}）：{exc.error.message!r}",
        flush=True,
      )
    else:
      print(f"[voice] 对话失败：{type(exc).__name__}", flush=True)
    reply = None

  if reply is None:
    if message.web_reply is not None:
      message.web_reply.set_result(None)
    return

  has_reply = bool(reply.strip())
  if has_reply:
    terminal.print_reply(reply)
  if message.web_reply is not None:
    message.web_reply.set_result(reply)
  if not has_reply or speak is None:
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


async def _serve(
  *,
  web_password: str | None,
  use_handy: bool,
  speak: Callable[[str], None] | None,
) -> None:
  """启动终端、定时检查和指定的输入，按入队顺序完成对话。

  Args:
      web_password: 网页密码；为 None 时不启动网页。
      use_handy: 是否监听 Handy 转写。
      speak: 播报函数，未开启时为 None。

  Raises:
      RuntimeError: 输入线程已停止。
  """
  async with AsyncExitStack() as sessions:
    if use_handy:
      from lota.inputs import handy

      sessions.enter_context(handy.lock_voice_socket(handy.SOCKET_PATH))

    scheduler = CronScheduler(workspace.WORKDIR / ".cron.json")
    model = build_model()
    mcp_tools = await load_tools(workspace.WORKDIR / "mcp.json", sessions)
    agent = build_agent(
      model, scheduler, mcp_tools, speak_replies=speak is not None,
    )
    invoke_agent = build_run_turn(agent)
    loop = asyncio.get_running_loop()
    active_turn: asyncio.Task[str] | None = None

    async def run_turn(query: str) -> str:
      """在独立任务中执行 Agent 回合，让 Esc 只取消这一轮。"""
      nonlocal active_turn
      active_turn = asyncio.create_task(invoke_agent(query))
      try:
        return await active_turn
      finally:
        active_turn = None

    def cancel_turn() -> None:
      """取消正在执行的回合，不打断已经开始的取消清理。"""
      if active_turn is not None and not active_turn.cancelling():
        active_turn.cancel()

    messages: Queue[InputMessage] = Queue(maxsize=MAX_PENDING_MESSAGES)
    stop = Event()
    workers = [
      Thread(
        target=terminal.collect_terminal,
        args=(messages, stop, lambda: loop.call_soon_threadsafe(cancel_turn)),
        daemon=True,
      ),
      Thread(
        target=cron.collect_cron,
        args=(scheduler, messages, stop),
        daemon=True,
      ),
    ]

    web_server = None
    if web_password is not None:
      from lota.inputs import web

      web_server, listener = sessions.enter_context(
        web.open_web_server(messages, password=web_password),
      )
      workers.append(Thread(
        target=web_server.run,
        kwargs={"sockets": [listener]},
        daemon=True,
      ))
    if use_handy:
      listener = sessions.enter_context(
        handy.open_voice_listener(handy.SOCKET_PATH),
      )
      workers.append(Thread(
        target=handy.collect_voice,
        args=(listener, messages, stop),
        daemon=True,
      ))

    print("\n你好呀 我是 lota~\n", flush=True)
    sessions.enter_context(patch_stdout(raw=True))

    for worker in workers:
      worker.start()
    try:
      while True:
        while all(worker.is_alive() for worker in workers):
          try:
            message = await asyncio.to_thread(
              messages.get, timeout=TIMEOUT_SECONDS,
            )
          except Empty:
            continue
          break
        else:
          raise RuntimeError("输入线程已停止")

        await _reply(run_turn, message, speak)
    finally:
      stop.set()
      if web_server is not None:
        web_server.should_exit = True
      for worker in workers:
        worker.join(timeout=TIMEOUT_SECONDS)


def main(argv: list[str] | None = None) -> None:
  """解析启动选项，默认启用终端输入和定时任务。

  Args:
      argv: 不含命令名的参数；为 None 时读取命令行。
  """
  parser = ArgumentParser(description="Lota 默认开启终端输入和定时任务。")
  parser.add_argument("--web", action="store_true", help="开启网页输入")
  parser.add_argument("--handy", action="store_true", help="开启 Handy 语音输入")
  parser.add_argument("--speak", action="store_true", help="开启本地语音播报")
  args = parser.parse_args(argv)

  for enabled, flag, extra, modules in (
    (args.web, "--web", "web", ("fastapi", "uvicorn")),
    (args.speak, "--speak", "voice", ("mlx_audio", "sounddevice")),
  ):
    if enabled and any(find_spec(module) is None for module in modules):
      parser.error(f"{flag} 缺少依赖，请安装：pip install '.[{extra}]'")

  web_password = None
  if args.web:
    web_password = dotenv_values(".env", interpolate=False).get(
      "LOTA_WEB_PASSWORD",
    ) or ""
    if not web_password.strip():
      parser.error("--web 需要在 .env 中设置 LOTA_WEB_PASSWORD")

  play_reply = None
  if args.speak:
    from lota.voice import speak

    play_reply = speak

  try:
    asyncio.run(_serve(
      web_password=web_password,
      use_handy=args.handy,
      speak=play_reply,
    ))
  except KeyboardInterrupt:
    return
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
  main()
