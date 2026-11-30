"""用固定时间验证 Cron 校验、匹配和入队规则。"""

import unittest
from datetime import datetime

from lota.tools.cron import CronScheduler


class CronSchedulerTest(unittest.TestCase):
  """验证内存调度器，不等待真实时间或调用模型。"""

  def test_requires_all_five_fields_to_match(self):
    """每个字段单独不匹配时都不能入队，包括日期和星期。"""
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

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 15))
    self.assertEqual(
      [job.prompt for job in scheduler.take_due_jobs()], ["跑测试"],
    )


  def test_rejects_invalid_expression_and_empty_prompt(self):
    """拒绝非五段、越界表达式和空提示词。"""
    scheduler = CronScheduler()
    for expression in ("* * * *", "* * * * * *", "60 * * * *", "@daily"):
      with self.subTest(expression=expression), self.assertRaises(ValueError):
        scheduler.schedule_cron(expression, "跑测试")

    with self.assertRaises(ValueError):
      scheduler.schedule_cron("* * * * *", "  ")


  def test_recurring_job_fires_only_once_in_the_same_minute(self):
    """到期取出后，同一分钟不再触发，下一次匹配仍可入队。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("*/2 * * * *", "检查状态")
    minute = datetime(2026, 6, 1, 9, 0)

    scheduler.poll_due_jobs(minute)
    job, = scheduler.take_due_jobs()
    scheduler.poll_due_jobs(minute.replace(second=59))
    scheduler.poll_due_jobs(minute.replace(minute=1))
    self.assertEqual(scheduler.take_due_jobs(), [])

    scheduler.poll_due_jobs(minute.replace(minute=2))
    self.assertEqual(scheduler.take_due_jobs(), [job])


  def test_pending_jobs_keep_order_without_duplicates(self):
    """未取出的计划不会越积越多，按原入队顺序交付。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("0 * * * *", "第一项")
    scheduler.schedule_cron("* * * * *", "第二项")

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 0))
    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 1))
    self.assertEqual(
      [job.prompt for job in scheduler.take_due_jobs()], ["第一项", "第二项"],
    )
    self.assertEqual(scheduler.take_due_jobs(), [])


  def test_one_time_job_is_removed_when_taken(self):
    """一次性计划取出后，下一次匹配也不再触发。"""
    scheduler = CronScheduler()
    scheduler.schedule_cron("* * * * *", "跑测试", recurring=False)

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 0))
    job, = scheduler.take_due_jobs()
    self.assertFalse(job.recurring)
    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 1))
    self.assertEqual(scheduler.take_due_jobs(), [])


  def test_schedule_list_and_cancel_pending_job(self):
    """创建后可以查看，取消后不会再交付已经入队的计划。"""
    scheduler = CronScheduler()
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")

    expression = "0 9 1 * 1"
    result = scheduler.schedule_cron(expression, "跑测试", recurring=False)
    job_id = result.split()[1].removesuffix(":")
    self.assertEqual(result, f"Scheduled {job_id}: {expression}")
    self.assertEqual(
      scheduler.list_crons(), f"{job_id}: {expression} (once) -> 跑测试",
    )

    scheduler.poll_due_jobs(datetime(2026, 6, 1, 9, 0))
    self.assertEqual(scheduler.cancel_cron(job_id), f"Cancelled {job_id}")
    self.assertEqual(scheduler.take_due_jobs(), [])
    self.assertEqual(scheduler.list_crons(), "No scheduled cron jobs.")


  def test_cancel_unknown_job(self):
    """不存在的计划不能假装取消成功。"""
    scheduler = CronScheduler()
    with self.assertRaisesRegex(ValueError, "Unknown cron job"):
      scheduler.cancel_cron("cron_missing")
