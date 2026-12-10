"""验证默认的终端与定时功能，以及可选功能开关。"""

import os
import pty
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from select import select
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
    master, slave = pty.openpty()
    self.addCleanup(os.close, master)
    self.addCleanup(os.close, slave)
    os.write(master, "终端测试\n".encode("utf-8"))
    result = subprocess.run(
      [sys.executable, "-c", TERMINAL_SERVER], cwd=workdir,
      env=os.environ | {
        "HOME": str(workdir), "PYTHONPATH": str(source),
        "TERM": "dumb", "PROMPT_TOOLKIT_NO_CPR": "1",
      },
      stdin=slave, stdout=slave, stderr=subprocess.PIPE,
      encoding="utf-8", timeout=10,
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    output = bytearray()
    while select([master], [], [], 0)[0]:
      output.extend(os.read(master, 4096))
    self.assertIn("[lota] 终端测试".encode("utf-8"), output)
    self.assertIn("[lota] 定时测试".encode("utf-8"), output)
    self.assertEqual(CronScheduler(cron_path).list_crons(),
                     "No scheduled cron jobs.")
    self.assertFalse((workdir / "Library").exists())


  def test_each_flag_enables_only_its_feature(self):
    """单独指定任一个选项，不会连带开启其他功能。"""
    defaults = dict(web_password=None, use_handy=False, speak=None)
    for flag, key, value in (
      ("--web", "web_password", "测试密码"),
      ("--handy", "use_handy", True),
      ("--speak", "speak", speak),
    ):
      with (
        self.subTest(flag=flag),
        patch.object(main, "find_spec", return_value=object()),
        patch.object(main, "dotenv_values", return_value={
          "LOTA_WEB_PASSWORD": "测试密码",
        }),
        patch.object(main, "_serve") as serve,
      ):
        main.main([flag])
        serve.assert_awaited_once_with(**(defaults | {key: value}))


  def test_web_requires_password(self):
    """.env 中没有有效密码时，即使环境变量有值也不启动网页。"""
    for config in (
      {}, {"LOTA_WEB_PASSWORD": None},
      {"LOTA_WEB_PASSWORD": ""}, {"LOTA_WEB_PASSWORD": "   "},
    ):
      with (
        self.subTest(config=config),
        patch.dict(os.environ, {"LOTA_WEB_PASSWORD": "环境变量密码"}),
        patch.object(main, "find_spec", return_value=object()),
        patch.object(main, "dotenv_values", return_value=config),
        patch.object(main, "_serve") as serve,
        redirect_stderr(StringIO()) as stderr,
        self.assertRaises(SystemExit) as error,
      ):
        main.main(["--web"])

      self.assertEqual(error.exception.code, 2)
      self.assertIn("LOTA_WEB_PASSWORD", stderr.getvalue())
      serve.assert_not_called()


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
