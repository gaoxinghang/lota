"""管理内存定时计划，并提供 Agent 工具。"""

from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from croniter import croniter


@dataclass
class CronJob:
  """保存一条定时计划及其最近入队时间。

  Attributes:
      id: 计划的唯一编号。
      cron: 五段式 Cron 表达式。
      prompt: 到点后要交给 Agent 的提示词。
      recurring: 是否周期执行；为 False 时仅交付一次。
      last_fired: 最近一次入队的本地时间，精确到分钟。
  """

  id: str
  cron: str
  prompt: str
  recurring: bool
  last_fired: datetime | None = None


class CronScheduler:
  """管理内存中的计划和待交付队列，由调用方串行使用。"""

  def __init__(self) -> None:
    """创建空的计划表和待交付队列。"""
    self._jobs: dict[str, CronJob] = {}
    self._queue: dict[str, CronJob] = {}


  def schedule_cron(
    self, cron: str, prompt: str, recurring: bool = True,
  ) -> str:
    """校验并登记一条定时计划。

    Args:
        cron: 五段式 Cron 表达式，日期和星期也必须同时匹配。
        prompt: 非空的任务提示词。
        recurring: 是否重复触发，默认重复。

    Returns:
        新计划的编号和时间表达式。

    Raises:
        ValueError: Cron 表达式无效或提示词为空。
    """
    if len(cron.split()) != 5 or not croniter.is_valid(cron):
      raise ValueError("Expected a valid five-field cron expression")
    if not prompt.strip():
      raise ValueError("Prompt cannot be empty")

    job = CronJob(f"cron_{uuid4().hex}", cron, prompt, recurring)
    self._jobs[job.id] = job
    return f"Scheduled {job.id}: {job.cron}"


  def list_crons(self) -> str:
    """列出当前定时计划的编号、表达式、触发模式和任务说明。

    Returns:
        每行一条计划；没有计划时返回 "No scheduled cron jobs."。
    """
    if not self._jobs:
      return "No scheduled cron jobs."

    return "\n".join(
      f"{job.id}: {job.cron} ({'recurring' if job.recurring else 'once'})"
      f" -> {job.prompt}"
      for job in self._jobs.values()
    )


  def cancel_cron(self, job_id: str) -> str:
    """取消指定计划，并从待交付队列移除它。

    Args:
        job_id: 登记时生成的计划编号。

    Returns:
        确认取消的计划编号。

    Raises:
        ValueError: 找不到该计划。
    """
    if self._jobs.pop(job_id, None) is None:
      raise ValueError(f"Unknown cron job: {job_id}")
    self._queue.pop(job_id, None)
    return f"Cancelled {job_id}"


  def poll_due_jobs(self, moment: datetime) -> None:
    """把当前分钟匹配的计划放入队列，不重复投递待交付的计划。

    Args:
        moment: 调用方提供的本地时间，不检查之前错过的分钟。
    """
    minute = moment.replace(second=0, microsecond=0, tzinfo=None)
    for job in self._jobs.values():
      if job.id in self._queue or job.last_fired == minute:
        continue
      if croniter.match(job.cron, minute, day_or=False):
        job.last_fired = minute
        self._queue[job.id] = job


  def take_due_jobs(self) -> list[CronJob]:
    """按入队顺序取出到期计划，并注销已取出的一次性计划。

    Returns:
        本次取出的计划；队列为空时返回空列表。
    """
    jobs = list(self._queue.values())
    self._queue.clear()
    for job in jobs:
      if not job.recurring:
        del self._jobs[job.id]
    return jobs
