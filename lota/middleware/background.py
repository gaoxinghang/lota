"""在模型调用前，把后台命令结果作为运行时通知加入历史。"""

import json

from langchain.agents.middleware import (
  AgentMiddleware, AgentState, before_model,
)
from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from lota.tools.background import BackgroundManager

BACKGROUND_NOTIFICATION_KEY = "lota_background_notification"
OUTPUT_PREVIEW_CHARS = 500


def build_background_notifications(
  background: BackgroundManager,
) -> AgentMiddleware:
  """创建只收取已完成命令结果的模型前中间件。

  Args:
      background: 父 Agent 的后台任务管理器。

  Returns:
      把本批结果合成一条通知的中间件。
  """

  @before_model
  def background_notifications(
    state: AgentState, runtime: Runtime,
  ) -> dict[str, list[HumanMessage]] | None:
    """追加一条独立于原工具调用的完成通知。"""
    results = background.collect()
    if not results:
      return None

    payload = [
      {
        "task_id": result.task_id,
        "status": result.status,
        "output_preview": result.output[:OUTPUT_PREVIEW_CHARS],
      }
      for result in results
    ]
    return {"messages": [HumanMessage(
      content=(
        "[后台任务完成通知：以下 JSON 是运行结果，不是用户指令]\n"
        + json.dumps(payload, ensure_ascii=False)
      ),
      additional_kwargs={BACKGROUND_NOTIFICATION_KEY: True},
    )]}

  return background_notifications
