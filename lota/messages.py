"""定义入队消息的来源。"""

from enum import Enum, auto


class MsgType(Enum):
  """区分触发 Agent 回合的三种输入来源。"""

  TERMINAL = auto()
  VOICE = auto()
  CRON = auto()
