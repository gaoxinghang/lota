"""离线验证语音后台的本机通信和清理行为。"""

import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class VoiceServiceTest(unittest.TestCase):
  """启动真实的 CLI 进程，但只在临时目录内使用 Unix socket。"""

  def setUp(self):
    """为每个测试准备独立的短路径，避免超过 Unix socket 路径限制。"""
    home = tempfile.TemporaryDirectory(prefix="lota-", dir="/tmp")
    self.addCleanup(home.cleanup)
    self.env = os.environ | {"HOME": home.name}
    self.path = Path(home.name) / "Library/Application Support/lota/voice.sock"
    self.command = [sys.executable, "-m", "lota.voice_service"]


  def _run(self, *args):
    """运行一个预计会退出的语音命令，收集其输出。"""
    return subprocess.run(
      [*self.command, *args], env=self.env, capture_output=True,
      text=True, encoding="utf-8", timeout=5,
    )


  def _start(self):
    """启动后台并等待它报告就绪。"""
    server = subprocess.Popen(
      [*self.command, "serve"], env=self.env, stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT, text=True, encoding="utf-8",
    )
    self.addCleanup(self._stop, server)
    ready, _, _ = select.select([server.stdout], [], [], 5)
    self.assertTrue(ready, "后台未报告就绪")
    self.assertIn("已就绪", server.stdout.readline())
    return server


  def _stop(self, server):
    """停止后台进程并回收子进程及管道。"""
    if server.poll() is None:
      server.send_signal(signal.SIGINT)
    try:
      server.communicate(timeout=5)
    except subprocess.TimeoutExpired:
      server.kill()
      server.communicate()
      raise


  def test_accepts_chinese_and_reports_stopped_service(self):
    """后台确认接收中文；正常退出后清理 socket，发送端明确报错。"""
    server = self._start()
    self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
    result = self._run("send", "你好\n测试语音")
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertEqual(result.stdout.strip(), "已接收")

    self._stop(server)
    self.assertFalse(self.path.exists())
    result = self._run("send", "你好")
    self.assertEqual(result.returncode, 1)
    self.assertIn("语音后台未运行", result.stderr)


  def test_refuses_second_server(self):
    """重复启动不会替换原有后台的 socket。"""
    self._start()
    result = self._run("serve")
    self.assertEqual(result.returncode, 1)
    self.assertIn("已在运行", result.stderr)
    self.assertEqual(self._run("send", "仍能接收").returncode, 0)


  def test_recovers_after_forced_exit(self):
    """异常退出留下 socket 时，下次启动可以恢复。"""
    server = self._start()
    server.kill()
    self._stop(server)
    self.assertTrue(self.path.is_socket())
    self._start()
    self.assertEqual(self._run("send", "恢复后接收").returncode, 0)


  def test_refuses_shared_directory(self):
    """收发两端都拒绝权限过宽的目录。"""
    self.path.parent.mkdir(parents=True)
    self.path.parent.chmod(0o755)
    for args in [("serve",), ("send", "你好")]:
      with self.subTest(command=args[0]):
        result = self._run(*args)
        self.assertEqual(result.returncode, 1)
        self.assertIn("仅当前用户可访问", result.stderr)
    self.assertFalse(self.path.exists())


  def test_rejects_empty_and_oversized_messages(self):
    """发送端在连接之前就拒绝空白或过大的消息。"""
    cases = [(" \n", "不能为空"), ("你" * 6_000, "不能超过")]
    for message, error in cases:
      with self.subTest(error=error):
        result = self._run("send", message)
        self.assertEqual(result.returncode, 1)
        self.assertIn(error, result.stderr)


  def test_rejects_invalid_utf8_without_stopping_server(self):
    """绕过发送命令的乱码不会收到回执，也不会使后台退出。"""
    self._start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
      client.settimeout(2)
      client.connect(str(self.path))
      client.sendall(b"\xff")
      client.shutdown(socket.SHUT_WR)
      self.assertEqual(client.recv(16), b"")
    self.assertEqual(self._run("send", "下一条正常消息").returncode, 0)


  def test_times_out_without_acknowledgement(self):
    """连接有人监听但迟迟没有回执时，不无限等待。"""
    self.path.parent.mkdir(mode=0o700, parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
      listener.bind(str(self.path))
      listener.listen()
      result = self._run("send", "你好")
    self.assertEqual(result.returncode, 1)
    self.assertIn("回执超时", result.stderr)
