"""创建可注册为工具的子 Agent 委派函数。"""

from collections.abc import Callable
from typing import Annotated

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from pydantic import StringConstraints

from lota.middleware.permission import permission_middleware
from lota.tools.files import edit_file, glob, read_file, write_file
from lota.tools.shell import bash


def build_subagent_tool(model: BaseChatModel) -> Callable[[str], str]:
  """创建不保存历史的子 Agent，并返回委派函数。

  Args:
      model: 尚未绑定工具的聊天模型。

  Returns:
      可注册到父 Agent 的委派函数。
  """
  child_agent = create_agent(
    model=model,
    system_prompt="你是子 Agent。用可用工具完成子任务，只返回最终结论。",
    tools=[bash, read_file, write_file, edit_file, glob],
    middleware=[
      permission_middleware,
    ],
  )

  def run_subagent(
    prompt: Annotated[
      str, StringConstraints(strip_whitespace=True, min_length=1)
    ],
  ) -> str:
    """委派一个独立的子任务，只返回最终结论。

    Args:
        prompt: 非空的任务描述，包含完成任务所需的上下文。

    Returns:
        子 Agent 的最终文本，或达到步数上限的提示。
    """
    try:
      result = child_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"max_concurrency": 1, "recursion_limit": 22},
      )
    except GraphRecursionError:
      return "Error: Subagent reached its step limit."
    return result["messages"][-1].text

  return run_subagent
