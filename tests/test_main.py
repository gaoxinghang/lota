"""验证默认的终端与定时功能，以及可选功能开关。"""

import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from lota import main
from lota.tools.cron import CronScheduler
from lota.voice import speak


TERMINAL_SERVER = '''
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

for name in (
  "fastapi", "mlx_audio", "sounddevice",
  "lota.inputs.web", "lota.inputs.handy", "lota.voice",
):
  sys.modules[name] = None

from lota import main

agent = SimpleNamespace(ainvoke=AsyncMock(side_effect=lambda state: state))
reply = main._reply


async def reply_then_interrupt(run_turn, message, speak):
  """处理两条消息后模拟用户退出。"""
  await reply(run_turn, message, speak)
  if agent.ainvoke.await_count == 2:
    raise KeyboardInterrupt


with (
  patch.object(main, "build_model"),
  patch.object(main, "build_agent", return_value=agent) as build_agent,
  patch.object(main, "_reply", reply_then_interrupt),
):
  main.main([])
  assert isinstance(build_agent.call_args.args[1], main.CronScheduler)
  assert not build_agent.call_args.kwargs["speak_replies"]
'''


class MainTest(unittest.TestCase):
  """验证可选功能互不绑定，缺少依赖时给出安装方式。"""

  def test_default_runs_without_optional_modules(self):
    """不导入可选模块也能处理终端输入和已保存的定时任务。"""
    workdir = Path(self.enterContext(TemporaryDirectory()))
    cron_path = workdir / ".cron.json"
    CronScheduler(cron_path).schedule_cron(
      "* * * * *", "定时测试", recurring=False,
    )
    source = Path(__file__).resolve().parents[1]
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as stdin, os.fdopen(write_fd, "wb") as writer:
      writer.write("终端测试\n".encode("utf-8"))
      writer.flush()  # 保持写端开启，不让终端线程提前读到 EOF。
      result = subprocess.run(
        [sys.executable, "-c", TERMINAL_SERVER], cwd=workdir,
        env=os.environ | {"HOME": str(workdir), "PYTHONPATH": str(source)},
        stdin=stdin, capture_output=True, encoding="utf-8", timeout=10,
      )
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("[lota] 终端测试", result.stdout)
    self.assertIn("[lota] 定时测试", result.stdout)
    self.assertEqual(CronScheduler(cron_path).list_crons(),
                     "No scheduled cron jobs.")
    self.assertFalse((workdir / "Library").exists())


  def test_each_flag_enables_only_its_feature(self):
    """单独指定任一个选项，不会连带开启其他功能。"""
    defaults = dict(use_web=False, use_handy=False, speak=None)
    for flag, key, value in (
      ("--web", "use_web", True),
      ("--handy", "use_handy", True),
      ("--speak", "speak", speak),
    ):
      with (
        self.subTest(flag=flag),
        patch.object(main, "find_spec", return_value=object()),
        patch.object(main, "_serve") as serve,
      ):
        main.main([flag])
        serve.assert_awaited_once_with(**(defaults | {key: value}))


  def test_missing_dependencies_explain_how_to_install(self):
    """启用未安装的功能时，报错并给出对应的 extra。"""
    for flag, extra in (("--web", "web"), ("--speak", "voice")):
      with (
        self.subTest(flag=flag),
        patch.object(main, "find_spec", return_value=None),
        redirect_stderr(StringIO()) as stderr,
        self.assertRaises(SystemExit) as error,
      ):
        main.main([flag])
      self.assertEqual(error.exception.code, 2)
      self.assertIn(f"pip install '.[{extra}]'", stderr.getvalue())
