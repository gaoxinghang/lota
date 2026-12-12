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


TERMINAL_SERVER = '''
import sys
from unittest.mock import Mock, patch

for name in ("fastapi", "lota.inputs.web"):
  sys.modules[name] = None

from lota import main


async def echo(state, *, stream_mode):
  """用输入模拟最后一次状态更新。"""
  yield "values", state


agent = Mock(astream=Mock(side_effect=echo))
reply = main._reply


async def reply_then_interrupt(run_turn, message):
  """处理两条消息后模拟用户退出。"""
  await reply(run_turn, message)
  if agent.astream.call_count == 2:
    raise KeyboardInterrupt


with (
  patch.object(main, "build_model"),
  patch.object(main, "build_agent", return_value=agent) as build_agent,
  patch.object(main, "_reply", reply_then_interrupt),
):
  main.main([])
  assert isinstance(build_agent.call_args.args[1], main.CronScheduler)
'''


class MainTest(unittest.TestCase):
  """验证默认终端功能和网页开关。"""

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


  def test_web_flag_passes_configured_password(self):
    """指定网页开关时，把配置的密码传给服务。"""
    with (
      patch.object(main, "find_spec", return_value=object()),
      patch.object(main, "dotenv_values", return_value={
        "LOTA_WEB_PASSWORD": "测试密码",
      }),
      patch.object(main, "_serve") as serve,
    ):
      main.main(["--web"])
      serve.assert_awaited_once_with(web_password="测试密码")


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


  def test_missing_web_dependencies_explain_how_to_install(self):
    """缺少网页依赖时，报错并给出安装命令。"""
    with (
      patch.object(main, "find_spec", return_value=None),
      redirect_stderr(StringIO()) as stderr,
      self.assertRaises(SystemExit) as error,
    ):
      main.main(["--web"])
    self.assertEqual(error.exception.code, 2)
    self.assertIn("pip install '.[web]'", stderr.getvalue())
