"""通过本机 Unix socket 接收语音转写文字。"""

import argparse
import fcntl
import os
import socket
import stat
from pathlib import Path

ACK = b"OK\n"
MAX_MESSAGE_BYTES = 16_384
TIMEOUT_SECONDS = 1


def _check_private_directory(directory: Path) -> None:
  """拒绝符号链接或对其他用户开放的 socket 目录。"""
  info = directory.lstat()
  if (
    not stat.S_ISDIR(info.st_mode)
    or info.st_uid != os.getuid()
    or info.st_mode & 0o077
  ):
    raise PermissionError(f"socket 目录必须仅当前用户可访问：{directory}")


def _receive(connection: socket.socket) -> None:
  """读取客户端发完的一条 UTF-8 消息，验证后返回回执。"""
  connection.settimeout(TIMEOUT_SECONDS)
  with connection.makefile("rb") as stream:
    payload = stream.read(MAX_MESSAGE_BYTES + 1)
  if len(payload) > MAX_MESSAGE_BYTES:
    return
  try:
    message = payload.decode("utf-8")
  except UnicodeDecodeError:
    return
  if message.strip():
    connection.sendall(ACK)


def _serve(path: Path) -> None:
  """串行接收本机消息，退出时移除自身的 socket。"""
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  _check_private_directory(path.parent)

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

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
      listener.bind(str(path))
      try:
        listener.listen()
        print("语音后台已就绪，按 Ctrl-C 停止。", flush=True)
        while True:
          connection, _ = listener.accept()
          with connection:
            try:
              _receive(connection)
            except (TimeoutError, ConnectionError):
              continue
      finally:
        path.unlink()


def _send(path: Path, message: str) -> None:
  """发送一条文字，只有收到后台回执才视为成功。"""
  data = message.encode("utf-8")
  if not message.strip():
    raise ValueError("消息不能为空")
  if len(data) > MAX_MESSAGE_BYTES:
    raise ValueError(f"消息不能超过 {MAX_MESSAGE_BYTES} 个 UTF-8 字节")

  _check_private_directory(path.parent)
  with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
    connection.settimeout(TIMEOUT_SECONDS)
    connection.connect(str(path))
    connection.sendall(data)
    connection.shutdown(socket.SHUT_WR)
    with connection.makefile("rb") as stream:
      if stream.readline(len(ACK) + 1) != ACK:
        raise RuntimeError("语音后台未确认接收")


def main() -> None:
  """启动语音后台，或向它发送一条测试文字。"""
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  commands.add_parser("serve", help="启动本机语音后台")
  sender = commands.add_parser("send", help="向后台发送文字")
  sender.add_argument("message", help="要发送的文字")
  args = parser.parse_args()

  path = Path.home() / "Library/Application Support/lota/voice.sock"
  if args.command == "serve":
    try:
      _serve(path)
    except KeyboardInterrupt:
      return
    except (OSError, RuntimeError) as exc:
      parser.exit(1, f"{exc}\n")
  else:
    try:
      _send(path, args.message)
    except (FileNotFoundError, ConnectionRefusedError):
      parser.exit(1, "语音后台未运行，请先执行 serve。\n")
    except TimeoutError:
      parser.exit(1, "等待语音后台回执超时。\n")
    except (OSError, RuntimeError, ValueError) as exc:
      parser.exit(1, f"{exc}\n")
    print("已接收")


if __name__ == "__main__":
  main()
