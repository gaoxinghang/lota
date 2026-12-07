"""定义入队消息及其来源。"""

from dataclasses import dataclass
from enum import Enum, auto


class MsgType(Enum):
  """区分触发 Agent 回合的输入来源。"""

  TERMINAL = auto()
  VOICE = auto()
  CRON = auto()
  WEB = auto()


@dataclass(frozen=True)
class QueuedMessage:
  """保存一条待处理的 Agent 输入。

  Attributes:
      text: 交给 Agent 的消息文字。
      source: 消息的输入来源。
      request_id: 网页请求编号，其他来源为 None。
  """

  text: str
  source: MsgType
  request_id: str | None = None
