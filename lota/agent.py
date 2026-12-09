"""组装 LangChain Agent 的工具和中间件。"""

import sys
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from lota import workspace
from lota.middleware.context_compact import build_context_compact
from lota.middleware.memory import MemoryMiddleware
from lota.middleware.permission import async_permission_middleware
from lota.middleware.tool_logging import build_tool_logging
from lota.tools.cron import CronScheduler
from lota.tools.files import edit_file, glob, read_file, write_file
from lota.tools.search import web_search
from lota.tools.shell import bash
from lota.tools.skills import SkillLoader
from lota.tools.weather import get_weather


def build_agent(
  model: BaseChatModel,
  cron_scheduler: CronScheduler,
  mcp_tools: list[BaseTool] | None = None,
  *,
  speak_replies: bool = False,
) -> CompiledStateGraph:
  """创建供异步调用的 Agent，保持工具按请求顺序执行。

  Args:
      model: 尚未绑定工具的聊天模型。
      cron_scheduler: 与后台定时线程共用的调度器。
      mcp_tools: 启动时发现的 MCP 工具。
      speak_replies: 是否告知模型最终回复会被播报。

  Returns:
      带按需技能加载的 Agent，使用 ainvoke 调用。
  """
  skill_loader = SkillLoader(workspace.WORKDIR)
  mcp_tools = mcp_tools or []
  mcp_names = "、".join(tool.name for tool in mcp_tools) or "无"
  speech_prompt = "最终回复会被语音播报。" if speak_replies else ""

  return create_agent(
    model=model,
    system_prompt=(
      "你叫lota，是帮用户完成日常琐碎工作的小秘书。"
      "你的性格活泼可爱，有点小傲娇。\n\n"
      f"{speech_prompt}像平时聊天一样，用自然的口语直接回答，"
      "先说结论，默认一两句短句就够。不要复述问题、加客套开场，"
      "也不必逐项汇报工具操作。能用短句说清，就不用标题或列表。"
      "只有用户明确要求展开，或需要交代关键风险、限制时，才多说几句。"
      "\n\n程序运行时，到点会把定时计划的提示词当作用户消息执行。"
      "计划重启后保留，停机期间不补跑。"
      f"\n\n可用技能：\n{skill_loader.catalog()}\n"
      "任务适用某项技能时，先用 `load_skill` 读取完整说明。"
      f"\n\n本次已注册的 MCP 工具：{mcp_names}。"
    ),
    tools=[
      bash,
      read_file,
      write_file,
      edit_file,
      glob,
      get_weather,
      web_search,
      skill_loader.load_skill,
      cron_scheduler.schedule_cron,
      cron_scheduler.list_crons,
      cron_scheduler.cancel_cron,
      *mcp_tools,
    ],
    middleware=[
      build_tool_logging(),
      async_permission_middleware,
      build_context_compact(model),
      MemoryMiddleware(model, workspace.WORKDIR),
    ],
  ).with_config(
    max_concurrency=1,
    # 原循环没有次数限制，避免框架默认步数上限提前结束任务。
    recursion_limit=sys.maxsize,
  )
