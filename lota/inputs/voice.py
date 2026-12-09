"""通过本机 Unix socket 接收 Handy 的语音转写并入队。"""

import fcntl
import socket
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from queue import Full, Queue
from threading import Event
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


ACK = b"OK\n"
BUSY = b"BUSY\n"
SOCKET_PATH = Path.home() / "Library/Application Support/lota/voice.sock"


@contextmanager
def lock_voice_socket(path: Path) -> Generator[None, None, None]:
  """锁住语音服务的 socket 路径，清理异常退出留下的 socket。

  Args:
      path: 本机语音 socket 的路径。

  Raises:
      RuntimeError: 另一个语音服务已经持锁。
      OSError: 无法准备路径、获取锁或清理旧 socket。
  """
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  with path.with_suffix(".lock").open("a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise RuntimeError("语音后台已在运行") from exc

    if path.exists() or path.is_symlink():
      if not stat.S_ISSOCK(path.lstat().st_mode):
        raise FileExistsError(f"路径已被其他文件占用：{path}")
      path.unlink()

    yield


@contextmanager
def open_voice_listener(path: Path) -> Generator[socket.socket, None, None]:
  """打开 Unix 监听 socket，退出时清理路径。

  Args:
      path: 已由调用方持锁的语音 socket 路径。

  Yields:
      设有接收超时的监听 socket。

  Raises:
      OSError: 绑定、监听或清理 socket 失败。
  """
  with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
    listener.bind(str(path))
    try:
      listener.listen()
      listener.settimeout(TIMEOUT_SECONDS)
      yield listener
    finally:
      path.unlink()


def _receive(
  connection: socket.socket,
  messages: Queue[InputMessage],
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
    messages.put_nowait(InputMessage(message, MsgType.VOICE))
  except Full:
    connection.sendall(BUSY)
  else:
    connection.sendall(ACK)


def collect_voice(
  listener: socket.socket,
  messages: Queue[InputMessage],
  stop: Event,
) -> None:
  """接收 Handy 转写并放入队列。

  Args:
      listener: 等待 Handy 连接的本机 socket。
      messages: 各输入来源共用的消息队列。
      stop: 服务停止事件。
  """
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
