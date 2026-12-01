"""用固定时间验证 Cron 校验、匹配和触发顺序。"""

import unittest
from datetime import datetime
from queue import Queue
from lota.tools.cron import CronScheduler


class CronSchedulerTest(unittest.TestCase):
  """验证内存调度器，不等待真实时间或调用模型。"""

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
    self.assertEqual(messages.get_nowait(), "跑测试")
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
    self.assertEqual(messages.get_nowait(), "检查状态")
    scheduler.enqueue_due_jobs(minute.replace(second=59), messages)
    scheduler.enqueue_due_jobs(minute.replace(minute=1), messages)
    self.assertTrue(messages.empty())
    scheduler.enqueue_due_jobs(minute.replace(minute=2), messages)
    self.assertEqual(messages.get_nowait(), "检查状态")


  def test_due_jobs_keep_registration_order(self):
    """同一分钟同时到期的计划按登记顺序入队。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("0 * * * *", "第一项")
    scheduler.schedule_cron("* * * * *", "第二项")

    messages = Queue()
    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 0), messages)
    self.assertEqual(messages.get_nowait(), "第一项")
    self.assertEqual(messages.get_nowait(), "第二项")


  def test_due_jobs_stay_available_until_there_is_room(self):
    """语音占满队列时不丢任务，有空位后按登记顺序提交。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("* * * * *", "第一项", recurring=False)
    scheduler.schedule_cron("* * * * *", "第二项", recurring=False)
    minute = datetime(2026, 6, 1, 9, 0)
    messages = Queue(maxsize=1)
    messages.put_nowait("语音")

    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(messages.get_nowait(), "语音")
    self.assertIn("第一项", scheduler.list_crons())
    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(messages.get_nowait(), "第一项")
    scheduler.enqueue_due_jobs(minute, messages)
    self.assertEqual(messages.get_nowait(), "第二项")
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")


  def test_one_time_job_is_removed_after_enqueueing(self):
    """一次性计划入队后，下一次匹配也不再触发。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("* * * * *", "跑测试", recurring=False)
    messages = Queue()

    scheduler.enqueue_due_jobs(datetime(2026, 6, 1, 9, 0), messages)
    self.assertEqual(messages.get_nowait(), "跑测试")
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


  def test_cancel_unknown_job(self):
    """不存在的计划不能假装取消成功。"""
    scheduler = CronScheduler()
    with self.assertRaisesRegex(ValueError, "Unknown cron job"):
      scheduler.cancel_cron("cron_missing")
