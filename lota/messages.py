"""定义入队消息及其来源。"""

from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum, auto


MAX_MESSAGE_BYTES = 16_384
TIMEOUT_SECONDS = 1


class MsgType(Enum):
  """区分触发 Agent 回合的输入来源。"""

  TERMINAL = auto()
  VOICE = auto()
  CRON = auto()
  WEB = auto()


@dataclass(frozen=True)
class InputMessage:
  """保存一条待处理的 Agent 输入。

  Attributes:
      text: 交给 Agent 的消息文字。
      source: 消息的输入来源。
      web_reply: 网页等待的回合结果；结果为 None 表示对话失败。
          非网页消息不设置此项。
  """

  text: str
  source: MsgType
  web_reply: Future[str | None] | None = None
