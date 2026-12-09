"""定期检查到期的计划，并将提示词交给消息队列。"""

from datetime import datetime
from queue import Queue
from threading import Event
from lota.messages import InputMessage
from lota.tools.cron import CronScheduler


CRON_POLL_SECONDS = 1


def collect_cron(
  scheduler: CronScheduler,
  messages: Queue[InputMessage],
  stop: Event,
) -> None:
  """每秒检查一次定时任务。

  Args:
      scheduler: 与 Agent 共用的计划调度器。
      messages: 各输入来源共用的消息队列。
      stop: 服务停止事件。
  """
  while not stop.is_set():
    scheduler.enqueue_due_jobs(datetime.now(), messages)
    stop.wait(CRON_POLL_SECONDS)
