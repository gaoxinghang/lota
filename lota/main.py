"""接收终端输入和定时任务，可按需开启网页输入。"""

import asyncio
from argparse import ArgumentParser
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack
from importlib.util import find_spec
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any
from dotenv import dotenv_values
from langchain_core.messages import (
  AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage,
)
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
TURN_TIMEOUT_SECONDS = 15 * 60
INPUT_LABELS = {
  MsgType.CRON: "[定时]",
  MsgType.WEB: "[网页]",
}


type RunTurn = Callable[[str], Coroutine[Any, Any, str]]


def _missing_tool_results(messages: list[BaseMessage]) -> list[ToolMessage]:
  """补齐超时打断的最后一批工具调用，确保下一轮消息成对。

  Args:
      messages: 超时前收到的最新消息列表。

  Returns:
      仅为缺少结果的调用生成的结果未知提示。
  """
  completed = set()
  for message in reversed(messages):
    if isinstance(message, ToolMessage):
      completed.add(message.tool_call_id)
      continue

    if isinstance(message, AIMessage):
      return [
        ToolMessage(
          content="任务超时，工具执行结果未知，请先核实实际状态。",
          tool_call_id=call["id"], name=call["name"], status="error",
        )
        for call in message.tool_calls if call["id"] not in completed
      ]

    break

  return []


def build_run_turn(
  agent: CompiledStateGraph, stream: terminal.ReplyStream | None = None,
) -> RunTurn:
  """创建逐段显示回复并保留对话历史的回合函数。

  Args:
      agent: 支持异步调用的 Agent。
      stream: 与输入框共享的显示区域；不传时只输出完整行。

  Returns:
      返回最终回复的协程函数，调用方须逐轮等待。
  """
  if stream is None:
    stream = terminal.ReplyStream()
  history: list[BaseMessage] = []

  async def run_turn(query: str) -> str:
    """流式显示主模型文字，正常结束或整轮超时时更新历史。"""
    nonlocal history
    messages = [*history, HumanMessage(content=query)]
    timeout = asyncio.timeout(TURN_TIMEOUT_SECONDS)
    try:
      async with timeout:
        async for mode, data in agent.astream(
          {"messages": messages}, stream_mode=["messages", "values"],
        ):
          if mode == "values":
            messages = data["messages"]
            last = messages[-1]
            if isinstance(last, AIMessage) and last.tool_calls:
              stream.finish()
            continue

          chunk, metadata = data
          if (
            metadata.get("langgraph_node") == "model"
            and isinstance(chunk, AIMessageChunk)
            and chunk.text
          ):
            stream.write(chunk.text)
    except TimeoutError:
      if not timeout.expired():
        raise
      reply = "本轮任务已超时，已停止等待，部分操作可能仍在执行。"
      history = [
        *messages, *_missing_tool_results(messages), AIMessage(content=reply),
      ]
    else:
      history = messages
      reply = history[-1].text
      if stream.active:
        return reply
    finally:
      stream.finish()

    if reply.startswith("Model call limits exceeded:"):
      terminal.print_reply(reply, label_color="red")
    elif reply.strip():
      terminal.print_reply(reply)
    return reply

  return run_turn


async def _reply(run_turn: RunTurn, message: InputMessage) -> None:
  """完成回合，在终端显示回复并回传网页结果。

  Args:
      run_turn: 执行 Agent 回合的异步函数。
      message: 本轮输入及可选的网页回传对象。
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
      print(f"[lota] 对话失败：{type(exc).__name__}", flush=True)
    reply = None

  if message.web_reply is not None:
    message.web_reply.set_result(reply)


async def _serve(*, web_password: str | None) -> None:
  """启动终端、定时检查和可选的网页，按入队顺序完成对话。

  Args:
      web_password: 网页密码；为 None 时不启动网页。

  Raises:
      RuntimeError: 输入线程已停止。
  """
  async with AsyncExitStack() as sessions:
    scheduler = CronScheduler(workspace.WORKDIR / ".cron.json")
    model = build_model()
    mcp_tools = await load_tools(workspace.WORKDIR / "mcp.json", sessions)
    agent = build_agent(model, scheduler, mcp_tools)
    stream = terminal.ReplyStream()
    invoke_agent = build_run_turn(agent, stream)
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
        args=(
          messages, stop,
          lambda: loop.call_soon_threadsafe(cancel_turn), stream,
        ),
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

      web_server, listeners = sessions.enter_context(
        web.open_web_server(messages, password=web_password),
      )
      workers.append(Thread(
        target=web_server.run,
        kwargs={"sockets": listeners},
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

        await _reply(run_turn, message)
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
  args = parser.parse_args(argv)

  web_password = None
  if args.web:
    if any(find_spec(module) is None for module in ("fastapi", "uvicorn")):
      parser.error("--web 缺少依赖，请安装：pip install '.[web]'")
    web_password = dotenv_values(".env", interpolate=False).get(
      "LOTA_WEB_PASSWORD",
    ) or ""
    if not web_password.strip():
      parser.error("--web 需要在 .env 中设置 LOTA_WEB_PASSWORD")

  try:
    asyncio.run(_serve(web_password=web_password))
  except KeyboardInterrupt:
    return
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
  main()
