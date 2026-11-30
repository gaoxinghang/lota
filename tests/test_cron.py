"""用固定时间验证 Cron 校验、匹配和入队规则。"""

import unittest
from datetime import datetime

from lota.cron import CronScheduler


class CronSchedulerTest(unittest.TestCase):
  """验证内存调度器，不等待真实时间或调用模型。"""

  def test_requires_all_five_fields_to_match(self):
    """每个字段单独不匹配时都不能入队，包括日期和星期。"""
    scheduler = CronScheduler()
    expected = scheduler.schedule_job("15 9 1 6 1", "跑测试")
    for expression in (
      "16 9 1 6 1",
      "15 10 1 6 1",
      "15 9 2 6 1",
      "15 9 1 7 1",
      "15 9 1 6 2",
    ):
      scheduler.schedule_job(expression, "不应触发")

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 15))
    self.assertEqual(scheduler.take_due_jobs(), [expected])


  def test_rejects_invalid_expression_and_empty_prompt(self):
    """拒绝非五段、越界表达式和空提示词。"""
    scheduler = CronScheduler()
    for expression in ("* * * *", "* * * * * *", "60 * * * *", "@daily"):
      with self.subTest(expression=expression), self.assertRaises(ValueError):
        scheduler.schedule_job(expression, "跑测试")

    with self.assertRaises(ValueError):
      scheduler.schedule_job("* * * * *", "  ")


  def test_recurring_job_fires_only_once_in_the_same_minute(self):
    """到期取出后，同一分钟不再触发，下一次匹配仍可入队。"""
    scheduler = CronScheduler()
    job = scheduler.schedule_job("*/2 * * * *", "检查状态")
    minute = datetime(2026, 6, 1, 9, 0)

    scheduler.poll_due_jobs(minute)
    self.assertEqual(scheduler.take_due_jobs(), [job])
    scheduler.poll_due_jobs(minute.replace(second=59))
    scheduler.poll_due_jobs(minute.replace(minute=1))
    self.assertEqual(scheduler.take_due_jobs(), [])

    scheduler.poll_due_jobs(minute.replace(minute=2))
    self.assertEqual(scheduler.take_due_jobs(), [job])


  def test_pending_jobs_keep_order_without_duplicates(self):
    """未取出的计划不会越积越多，按原入队顺序交付。"""
    scheduler = CronScheduler()
    first = scheduler.schedule_job("0 * * * *", "第一项")
    second = scheduler.schedule_job("* * * * *", "第二项")

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 0))
    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 1))
    self.assertEqual(scheduler.take_due_jobs(), [first, second])
    self.assertEqual(scheduler.take_due_jobs(), [])


  def test_one_time_job_is_removed_when_taken(self):
    """一次性计划取出后，下一次匹配也不再触发。"""
    scheduler = CronScheduler()
    job = scheduler.schedule_job("* * * * *", "跑测试", recurring=False)

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 0))
    self.assertEqual(scheduler.take_due_jobs(), [job])
    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 1))
    self.assertEqual(scheduler.take_due_jobs(), [])
