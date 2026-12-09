"""从交互终端接收文字并入队。"""

import os
import sys
from queue import Full, Queue
from select import select
from threading import Event
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


def collect_terminal(
  fd: int,
  messages: Queue[InputMessage],
  stop: Event,
) -> None:
  """从终端读取文字，队满时提示重试。

  Args:
      fd: 终端输入的文件描述符。
      messages: 各输入来源共用的消息队列。
      stop: 服务停止事件。
  """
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
      messages.put_nowait(InputMessage(message, MsgType.TERMINAL))
    except Full:
      print("[terminal] 队列已满，请稍后重试", file=sys.stderr, flush=True)
