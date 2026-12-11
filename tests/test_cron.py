"""用固定时间验证 Cron 校验、匹配和触发顺序。"""

import unittest
from datetime import datetime
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from unittest.mock import patch
from lota.messages import MsgType, InputMessage
from lota.tools.cron import CronScheduler


class CronSchedulerTest(unittest.TestCase):
  """验证调度器，不等待真实时间或调用模型。"""

  def setUp(self):
    """为落盘测试准备独立目录。"""
    self.path = Path(self.enterContext(TemporaryDirectory())) / "cron.json"

  def test_requires_all_five_fields_to_match(self):
    """五个字段都必须匹配，包括日期和星期。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("15 9 1 6 1", "跑测试")
    for expression in (
      "16 9 1 6 1",
      "15 10 1 6 1",
      "15 9 2 6 1",
      "15 9 1 7 1",
      "15 9 1 6 2",
    ):
      scheduler.schedule_cron(expression, "不应触发")

    messages = Queue()
    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 15), messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("跑测试", MsgType.CRON),
    )
    self.assertTrue(messages.empty())


  def test_rejects_invalid_expression_and_empty_prompt(self):
    """拒绝非五段、越界表达式和空提示词。"""
    scheduler = CronScheduler()
    for expression in ("* * * *", "* * * * * *", "60 * * * *", "@daily"):
      with self.subTest(expression=expression), self.assertRaises(ValueError):
        scheduler.schedule_cron(expression, "跑测试")

    with self.assertRaises(ValueError):
      scheduler.schedule_cron("* * * * *", "  ")


  def test_recurring_job_fires_only_once_in_the_same_minute(self):
    """同一分钟不重复触发，下一次匹配仍可入队。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("*/2 * * * *", "检查状态")
    minute = datetime(2026, 6, 1, 9, 0)

    messages = Queue()
    scheduler.enqueue_due_jobs(minute, messages)
    expected = InputMessage("检查状态", MsgType.CRON)
    self.assertEqual(messages.get_nowait(), expected)
    scheduler.enqueue_due_jobs(minute.replace(second=59), messages)
    scheduler.enqueue_due_jobs(minute.replace(minute=1), messages)
    self.assertTrue(messages.empty())
    scheduler.enqueue_due_jobs(minute.replace(minute=2), messages)
    self.assertEqual(messages.get_nowait(), expected)


  def test_due_jobs_keep_registration_order(self):
    """同一分钟同时到期的计划按登记顺序入队。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("0 * * * *", "第一项")
    scheduler.schedule_cron("* * * * *", "第二项")

    messages = Queue()
    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 0), messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("第一项", MsgType.CRON),
    )
    self.assertEqual(
      messages.get_nowait(), InputMessage("第二项", MsgType.CRON),
    )


  def test_due_jobs_stay_available_until_there_is_room(self):
    """队列满时计划仍保留，重启后也能按登记顺序提交。"""
    scheduler = CronScheduler(self.path)
    scheduler.schedule_cron("* * * * *", "第一项", recurring=False)
    scheduler.schedule_cron("* * * * *", "第二项", recurring=False)
    minute = datetime(2026, 6, 1, 9, 0)
    messages = Queue(maxsize=1)
    terminal_message = InputMessage("终端输入", MsgType.TERMINAL)
    messages.put_nowait(terminal_message)

    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(messages.get_nowait(), terminal_message)
    scheduler = CronScheduler(self.path)
    self.assertIn("第一项", scheduler.list_crons())
    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("第一项", MsgType.CRON),
    )
    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("第二项", MsgType.CRON),
    )
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")


  def test_one_time_job_is_removed_after_enqueueing(self):
    """一次性计划入队后，下一次匹配也不再触发。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("* * * * *", "跑测试", recurring=False)
    messages = Queue()

    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 0), messages)
    self.assertEqual(
      messages.get_nowait(), InputMessage("跑测试", MsgType.CRON),
    )
    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 1), messages)
    self.assertTrue(messages.empty())


  def test_schedule_list_and_cancel_job(self):
    """创建后可以查看，取消后到点也不会触发。"""
    scheduler = CronScheduler()
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")

    expression = "0 9 1 * 1"
    result = scheduler.schedule_cron(expression, "跑测试", recurring=False)
    job_id = result.split()[1].removesuffix(":")
    self.assertEqual(result, f"Scheduled {job_id}: {expression}")
    self.assertEqual(
      scheduler.list_crons(), f"{job_id}: {expression} (once) -> 跑测试",
    )

    self.assertEqual(scheduler.cancel_cron(job_id), f"Cancelled {job_id}")
    messages = Queue()
    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 0), messages)
    self.assertTrue(messages.empty())
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")


  def test_jobs_keep_their_state_across_restarts(self):
    """恢复待执行计划，保留取消和触发记录。"""
    scheduler = CronScheduler(self.path)
    scheduler.schedule_cron("* * * * *", "周期任务")
    scheduler.schedule_cron("1 9 * * *", "一次性任务", recurring=False)
    cancelled = scheduler.schedule_cron("* * * * *", "已取消")
    scheduler.cancel_cron(cancelled.split()[1].removesuffix(":"))

    messages = Queue()
    minute = datetime(2026, 6, 1, 9, 0)
    scheduler.enqueue_due_jobs(minute, messages)
    expected = InputMessage("周期任务", MsgType.CRON)
    self.assertEqual(messages.get_nowait(), expected)
    self.assertTrue(messages.empty())

    scheduler = CronScheduler(self.path)
    scheduler.enqueue_due_jobs(minute, messages)
    self.assertTrue(messages.empty())
    scheduler.enqueue_due_jobs(minute.replace(minute=1), messages)
    self.assertEqual(messages.get_nowait(), expected)
    self.assertEqual(
      messages.get_nowait(), InputMessage("一次性任务", MsgType.CRON),
    )

    scheduler = CronScheduler(self.path)
    self.assertNotIn("一次性任务", scheduler.list_crons())
    self.assertNotIn("已取消", scheduler.list_crons())
    scheduler.enqueue_due_jobs(minute.replace(minute=2), messages)
    self.assertEqual(messages.get_nowait(), expected)
    self.assertTrue(messages.empty())


  def test_rejects_invalid_storage(self):
    """存档损坏时明确报错，而不是当成空计划表覆盖。"""
    self.path.write_text("[", encoding="utf-8")
    with self.assertRaisesRegex(ValueError, "定时计划文件无效"):
      CronScheduler(self.path)
    self.assertEqual(self.path.read_text(encoding="utf-8"), "[")


  def test_failed_save_keeps_existing_state(self):
    """取消未能落盘时，内存和磁盘都继续保留原计划。"""
    scheduler = CronScheduler(self.path)
    scheduled = scheduler.schedule_cron("* * * * *", "周期任务")
    job_id = scheduled.split()[1].removesuffix(":")
    with patch.object(Path, "replace", side_effect=OSError("无法替换")):
      with self.assertRaises(OSError):
        scheduler.cancel_cron(job_id)
    self.assertIn(job_id, scheduler.list_crons())
    self.assertIn(job_id, CronScheduler(self.path).list_crons())
    self.assertEqual(list(self.path.parent.iterdir()), [self.path])


  def test_cancel_unknown_job(self):
    """不存在的计划不能假装取消成功。"""
    scheduler = CronScheduler()
    with self.assertRaisesRegex(ValueError, "Unknown cron job"):
      scheduler.cancel_cron("cron_missing")
