"""读取终端输入并显示回复。"""

import asyncio
import os
import signal
import sys
from collections.abc import Callable
from queue import Full, Queue
from threading import Event
from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app_session
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.text import Text
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


INPUT_COLOR = "green"


def collect_terminal(
  messages: Queue[InputMessage],
  stop: Event,
  on_escape: Callable[[], None],
) -> None:
  """在后台维护输入框，使模型处理期间仍能接收输入。

  Args:
      messages: 各输入来源共用的消息队列。
      stop: 服务停止事件。
      on_escape: 在终端线程中执行的 Esc 回调。
  """
  bindings = KeyBindings()

  @bindings.add("escape")
  def escape(_event: KeyPressEvent) -> None:
    """通知服务取消当前回合，不修改编辑中的文字。"""
    on_escape()

  @bindings.add("c-c")
  def interrupt(_event: KeyPressEvent) -> None:
    """通知主线程退出服务。"""
    os.kill(os.getpid(), signal.SIGINT)

  session = PromptSession(
    "[输入] ", history=DummyHistory(), output=get_app_session().output,
    key_bindings=bindings,
    style=Style.from_dict({"prompt": f"bold ansi{INPUT_COLOR}"}),
  )
  session.app.ttimeoutlen = session.app.timeoutlen = 0.1  # 区分 Esc 与组合键。

  async def exit_when_stopped() -> None:
    """服务退出时结束等待，交还终端控制权。"""
    while not stop.is_set():
      await asyncio.sleep(TIMEOUT_SECONDS / 2)
    session.app.erase_when_done = True
    session.app.exit(exception=EOFError)

  with asyncio.Runner() as runner:
    while not stop.is_set():
      try:
        text = runner.run(session.prompt_async(
          handle_sigint=False,
          pre_run=lambda: session.app.create_background_task(
            exit_when_stopped(),
          ),
        )).strip()
      except EOFError:
        return
      if not text:
        continue
      if len(text.encode("utf-8")) > MAX_MESSAGE_BYTES:
        print("[terminal] 输入超过长度限制", file=sys.stderr, flush=True)
        continue
      try:
        messages.put_nowait(InputMessage(text, MsgType.TERMINAL))
      except Full:
        print("[terminal] 队列已满，请稍后重试", file=sys.stderr, flush=True)


def print_input(label: str, text: str) -> None:
  """在终端显示带绿色来源标签的输入。

  Args:
      label: 输入来源的标签。
      text: 收到的输入原文。
  """
  Console(soft_wrap=True).print(
    Text.assemble((label, f"bold {INPUT_COLOR}"), f" {text}"),
  )


def print_chunk(text: str, *, first: bool) -> None:
  """立即显示主模型的文字片段，只在开头打印一次标签。

  Args:
      text: 本次新增的回复文字。
      first: 是否为本条回复的首段。
  """
  if first:
    Console(soft_wrap=True).print(Text("\n[lota] ", style="bold cyan"), end="")
  print(text, end="", flush=True)


def print_reply(reply: str, *, label_color: str = "cyan") -> None:
  """显示带彩色标签的终端回复。

  Args:
      reply: 要显示的正文。
      label_color: [lota] 标签的颜色。
  """
  Console(soft_wrap=True).print(
    Text.assemble("\n", ("[lota]", f"bold {label_color}"), f" {reply}\n"),
  )
