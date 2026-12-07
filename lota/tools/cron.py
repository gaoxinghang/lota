"""管理定时计划，并提供 Agent 工具。"""

from datetime import datetime
from pathlib import Path
from queue import Full, Queue
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4
from croniter import croniter
from pydantic import TypeAdapter
from pydantic.dataclasses import dataclass
from lota.messages import MsgType, QueuedMessage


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


  def __post_init__(self) -> None:
    """在新建和从磁盘恢复时校验计划内容。"""
    if len(self.cron.split()) != 5 or not croniter.is_valid(self.cron):
      raise ValueError("Expected a valid five-field cron expression")
    if not self.prompt.strip():
      raise ValueError("Prompt cannot be empty")


CRON_JOBS_ADAPTER = TypeAdapter(list[CronJob])


class CronScheduler:
  """管理 Agent 和后台线程共用的定时计划。"""

  def __init__(self, path: Path | None = None) -> None:
    """从磁盘加载计划，未指定路径时只保存在内存。

    Args:
        path: 计划文件路径，父目录须已存在。

    Raises:
        OSError: 无法读取已有文件。
        ValueError: 计划文件格式无效。
    """
    self._path = path
    self._jobs: dict[str, CronJob] = {}
    self._lock = Lock()
    if path is None:
      return
    try:
      jobs = CRON_JOBS_ADAPTER.validate_json(path.read_bytes())
    except FileNotFoundError:
      return
    except ValueError as exc:
      raise ValueError(f"定时计划文件无效：{path}") from exc
    self._jobs = {job.id: job for job in jobs}


  def _save(self, jobs: dict[str, CronJob]) -> None:
    """调用方持锁时写入临时文件，再原子替换计划文件。"""
    if self._path is None:
      return
    data = CRON_JOBS_ADAPTER.dump_json(list(jobs.values()), indent=2)
    with NamedTemporaryFile(
      dir=self._path.parent,
      prefix=f"{self._path.name}.",
      delete_on_close=False,
    ) as stream:
      stream.write(data)
      stream.flush()
      Path(stream.name).replace(self._path)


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
        OSError: 无法保存新计划。
    """
    job = CronJob(f"cron_{uuid4().hex}", cron, prompt, recurring)
    with self._lock:
      jobs = self._jobs.copy()
      jobs[job.id] = job
      self._save(jobs)
      self._jobs = jobs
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
        OSError: 无法保存取消结果。
    """
    with self._lock:
      if job_id not in self._jobs:
        raise ValueError(f"Unknown cron job: {job_id}")
      jobs = self._jobs.copy()
      del jobs[job_id]
      self._save(jobs)
      self._jobs = jobs
    return f"Cancelled {job_id}"


  def enqueue_due_jobs(
    self,
    moment: datetime,
    messages: Queue[QueuedMessage],
  ) -> None:
    """按登记顺序提交到期任务，只有入队成功才标记为已触发。

    Args:
        moment: 调用方提供的本地时间，不检查之前错过的分钟。
        messages: 存放待处理消息的队列；队列满时停止本次提交。

    Raises:
        OSError: 无法保存已触发的计划状态。
    """
    minute = moment.replace(second=0, microsecond=0, tzinfo=None)
    completed = []
    changed = False
    with self._lock:
      for job in self._jobs.values():
        if job.last_fired == minute:
          continue
        if not croniter.match(job.cron, minute, day_or=False):
          continue
        try:
          messages.put_nowait(QueuedMessage(job.prompt, MsgType.CRON))
        except Full:
          break
        job.last_fired = minute
        changed = True
        if not job.recurring:
          completed.append(job.id)

      for job_id in completed:
        del self._jobs[job_id]
      if changed:
        self._save(self._jobs)
