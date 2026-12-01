"""管理内存定时计划，并提供 Agent 工具。"""

from dataclasses import dataclass
from datetime import datetime
from queue import Full, Queue
from threading import Lock
from uuid import uuid4
from croniter import croniter


@dataclass
class CronJob:
  """保存一条定时计划及其最近触发时间。

  Attributes:
      id: 计划的唯一编号。
      cron: 五段式 Cron 表达式。
      prompt: 到点后要交给 Agent 的提示词。
      recurring: 是否周期执行；为 False 时仅交付一次。
      last_fired: 最近一次触发的本地时间，精确到分钟。
  """

  id: str
  cron: str
  prompt: str
  recurring: bool
  last_fired: datetime | None = None


class CronScheduler:
  """管理 Agent 和后台线程共用的内存定时计划。"""

  def __init__(self) -> None:
    """创建空的计划表。"""
    self._jobs: dict[str, CronJob] = {}
    self._lock = Lock()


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
    with self._lock:
      self._jobs[job.id] = job
    return f"Scheduled {job.id}: {job.cron}"


  def list_crons(self) -> str:
    """列出当前定时计划的编号、表达式、触发模式和任务说明。

    Returns:
        每行一条计划；没有计划时返回 "No scheduled cron jobs."。
    """
    with self._lock:
      if not self._jobs:
        return "No scheduled cron jobs."
      return "\n".join(
        f"{job.id}: {job.cron} ({'recurring' if job.recurring else 'once'})"
        f" -> {job.prompt}"
        for job in self._jobs.values()
      )


  def cancel_cron(self, job_id: str) -> str:
    """取消指定计划。

    Args:
        job_id: 登记时生成的计划编号。

    Returns:
        确认取消的计划编号。

    Raises:
        ValueError: 找不到该计划。
    """
    with self._lock:
      if self._jobs.pop(job_id, None) is None:
        raise ValueError(f"Unknown cron job: {job_id}")
    return f"Cancelled {job_id}"


  def enqueue_due_jobs(self, moment: datetime, messages: Queue[str]) -> None:
    """按登记顺序提交到期任务，只有入队成功才标记为已触发。

    Args:
        moment: 调用方提供的本地时间，不检查之前错过的分钟。
        messages: 存放提示词的队列；队列满时停止本次提交。
    """
    minute = moment.replace(second=0, microsecond=0, tzinfo=None)
    completed = []
    with self._lock:
      for job in self._jobs.values():
        if job.last_fired == minute:
          continue
        if not croniter.match(job.cron, minute, day_or=False):
          continue
        try:
          messages.put_nowait(job.prompt)
        except Full:
          break
        job.last_fired = minute
        if not job.recurring:
          completed.append(job.id)

      for job_id in completed:
        del self._jobs[job_id]
