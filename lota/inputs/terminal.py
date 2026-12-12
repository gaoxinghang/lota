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
from prompt_toolkit.filters import Condition, is_done
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import ConditionalContainer, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.text import Text
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


INPUT_COLOR = "green"


class ReplyStream:
  """在输入框上方预览未完成的行，只把完整行写入终端历史。"""

  def __init__(self) -> None:
    """创建一个供回合和终端输入线程共用的显示区域。"""
    self._line = ""
    self._first_line = True


  @property
  def active(self) -> bool:
    """当前回复是否已开始流式显示。"""
    return bool(self._line) or not self._first_line


  def preview(self) -> list[tuple[str, str]]:
    """生成输入框上方的预览。

    Returns:
        未完成行的样式和文字片段，没有待显示的文字时为空列表。
    """
    line = self._line
    if not line:
      return []
    parts = [("bold ansicyan", "[lota] ")] if self._first_line else []
    parts.extend([("", line), ("[SetCursorPosition]", "")])  # 长行跟随末尾。
    return parts


  def write(self, text: str) -> None:
    """提交完整行，刷新末尾未换行的文字。

    Args:
        text: 本次新增的主模型回复片段。
    """
    lines, newline, self._line = (self._line + text).rpartition("\n")
    if newline:
      if self._first_line:
        self._first_line = False
        Console(soft_wrap=True).print(
          Text.assemble("\n", ("[lota]", "bold cyan"), f" {lines}"),
        )
      else:
        print(lines, flush=True)

    app = get_app_session().app
    if app is not None:
      app.invalidate()


  def finish(self) -> None:
    """将最后一行写入终端历史，并为下一条回复重置标签。"""
    if self.active:
      self.write("\n\n")
      self._first_line = True


def collect_terminal(
  messages: Queue[InputMessage],
  stop: Event,
  on_escape: Callable[[], None],
  stream: ReplyStream,
) -> None:
  """在后台维护输入框，使模型处理期间仍能接收输入。

  Args:
      messages: 各输入来源共用的消息队列。
      stop: 服务停止事件。
      on_escape: 在终端线程中执行的 Esc 回调。
      stream: 由主线程更新的流式回复。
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

  preview = Window(
    FormattedTextControl(stream.preview, show_cursor=False),
    wrap_lines=True, dont_extend_height=True,
  )
  visible = Condition(lambda: bool(stream.preview())) & ~is_done
  layout = session.app.layout
  layout.container = HSplit([
    ConditionalContainer(preview, visible), layout.container,
  ])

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


def print_reply(reply: str, *, label_color: str = "cyan") -> None:
  """显示带彩色标签的终端回复。

  Args:
      reply: 要显示的正文。
      label_color: [lota] 标签的颜色。
  """
  Console(soft_wrap=True).print(
    Text.assemble("\n", ("[lota]", f"bold {label_color}"), f" {reply}\n"),
  )
