"""用模拟子进程验证后台执行、退出状态和结果收取。"""

import signal
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from fake_model import ToolCallingModel
from lota import workspace
from lota.agent import build_agent
from lota.tools import background
from lota.tools.background import BackgroundManager, BackgroundResult


class BackgroundTest(unittest.TestCase):
  """保留真实工作线程，不执行真实的 Shell 命令。"""

  def setUp(self):
    """创建后台管理器并拦截其子进程和进程组信号。"""
    self.workdir = Path(self.enterContext(TemporaryDirectory()))
    self.manager = BackgroundManager(self.workdir)
    self.popen = self.enterContext(patch.object(subprocess, "Popen"))
    self.process = self.popen.return_value.__enter__.return_value
    self.killpg = self.enterContext(patch.object(
      background.os, "killpg", create=True,
    ))
    self.workers: list[Thread] = []
    self.enterContext(patch.object(background, "Thread", self.make_thread))


  def make_thread(self, **kwargs) -> Thread:
    """创建真实线程并保留引用，供测试等待它结束。"""
    worker = Thread(**kwargs)
    self.workers.append(worker)
    return worker


  def join_worker(self):
    """等待最近启动的线程，超时则让测试失败。"""
    worker = self.workers[-1]
    worker.join(timeout=5)
    self.assertFalse(worker.is_alive())


  def test_agent_continues_before_background_finishes(self):
    """拿到启动回执后，下一个工具和模型仍能继续运行。"""
    waiting, release = Event(), Event()

    def communicate(*, timeout):
      waiting.set()
      if not release.wait(timeout=5):
        raise subprocess.TimeoutExpired("test", timeout)
      return "hello", " world"

    self.process.communicate.side_effect = communicate
    self.process.returncode = 0
    model = ToolCallingModel(responses=[
      AIMessage(content="", tool_calls=[
        {
          "name": "bash",
          "args": {"command": "echo hello", "run_in_background": True},
          "id": "background",
        },
        {"name": "todo_write", "args": {"todos": []}, "id": "todo"},
      ]),
      AIMessage(content="done"),
    ])
    with (
      patch.object(workspace, "WORKDIR", self.workdir),
      patch("lota.agent.BackgroundManager", return_value=self.manager),
      patch("builtins.print"),
    ):
      try:
        result = build_agent(model).invoke({"messages": []})
        self.assertTrue(waiting.wait(timeout=5))
        self.assertEqual(self.manager.collect(), [])
      finally:
        release.set()
        if self.workers:
          self.join_worker()

    results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    self.assertEqual([m.tool_call_id for m in results], ["background", "todo"])
    self.assertEqual(results[0].text, "Background task bg_0001 started.")
    self.assertEqual(results[1].status, "success")
    self.assertEqual(result["messages"][-1].text, "done")
    self.assertEqual(self.manager.collect(), [
      BackgroundResult("bg_0001", "completed", "hello world"),
    ])
    self.assertEqual(self.manager.collect(), [])
    self.assertEqual(self.popen.call_args.kwargs["cwd"], self.workdir)
    self.assertEqual(self.popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
    self.process.communicate.assert_called_once_with(timeout=120)


  def test_nonzero_exit_marks_task_failed(self):
    """命令即使没有输出，也会因非零退出码失败。"""
    self.process.communicate.return_value = ("", "")
    self.process.returncode = 3
    task_id = self.manager.start("exit 3")
    self.join_worker()
    self.assertEqual(self.manager.collect(), [BackgroundResult(
      task_id, "failed", "Error: command exited with status 3\n(no output)",
    )])


  def test_timeout_stops_process(self):
    """超时会清理进程并回传失败。"""
    self.process.pid = 1234
    self.process.returncode = None
    self.process.communicate.side_effect = subprocess.TimeoutExpired(
      "test", 120,
    )
    task_id = self.manager.start("test")
    self.join_worker()
    self.assertEqual(self.manager.collect(), [
      BackgroundResult(task_id, "failed", "Error: Timeout (120s)"),
    ])
    if background.os.name == "posix":
      self.assertTrue(self.popen.call_args.kwargs["start_new_session"])
      self.killpg.assert_called_once_with(1234, signal.SIGKILL)
    else:
      self.process.kill.assert_called_once_with()


  def test_launch_failure_keeps_task_id(self):
    """无法启动子进程时，队列仍会收到对应编号的失败结果。"""
    self.popen.side_effect = OSError("launch failed")
    task_id = self.manager.start("test")
    self.join_worker()
    self.assertEqual(self.manager.collect(), [
      BackgroundResult(task_id, "failed", "Error: launch failed"),
    ])
