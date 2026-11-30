"""入口：读取输入、运行 Agent，显示并播报回复。"""

from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from threading import Event, Thread

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from lota.agent import build_agent
from lota.model import build_model
from lota.tools.cron import CronScheduler
from lota.voice import speak

PROMPT = "lota › "

def build_run_turn(agent: CompiledStateGraph) -> Callable[[str], str]:
  """创建一个保留对话历史的回合函数。

  Args:
      agent: 同步调用的 Agent。

  Returns:
      接收请求并返回最终回复的函数，调用方须串行执行。
  """
  history: list[BaseMessage] = []

  def run_turn(query: str) -> str:
    """执行一轮，只在成功后更新历史。"""
    nonlocal history
    result = agent.invoke({"messages": [*history, HumanMessage(content=query)]})
    history = result["messages"]
    return history[-1].text

  return run_turn


def _speak_reply(reply: str) -> None:
  """播报非空回复，失败或中断只打印提示。"""
  if not reply.strip():
    return
  try:
    with redirect_stdout(StringIO()):
      speak(reply)
  except KeyboardInterrupt:
    print("[voice] 播报已停止")
  except Exception as exc:
    print(f"[voice] 播报失败：{exc}")


def _run_cron_jobs(
  scheduler: CronScheduler, run_turn: Callable[[str], str], stop: Event,
) -> None:
  """按本地时间检查计划，依次执行并播报本批到期任务。"""
  while not stop.wait(1):
    scheduler.poll_due_jobs(datetime.now())
    for job in scheduler.take_due_jobs():
      if stop.is_set():
        return
      try:
        reply = run_turn(job.prompt)
      except Exception as exc:
        print(f"\n[cron {job.id}] 执行失败：{exc}\n", flush=True)
      else:
        print(f"\n[cron {job.id}] {reply}\n", flush=True)
        _speak_reply(reply)
      finally:
        print(PROMPT, end="", flush=True)


def main() -> None:
  """启动交互式 REPL，输入 q 或按 Ctrl-C 退出。"""
  try:
    import readline

    readline.parse_and_bind("set bind-tty-special-chars off")
    readline.parse_and_bind("set input-meta on")
    readline.parse_and_bind("set output-meta on")
    readline.parse_and_bind("set convert-meta off")
  except ImportError:
    pass

  scheduler = CronScheduler()
  agent = build_agent(build_model(), cron_scheduler=scheduler)
  run_turn = build_run_turn(agent)
  stop = Event()
  worker = Thread(
    target=_run_cron_jobs,
    args=(scheduler, run_turn, stop),
    daemon=True,
  )
  print("lota · 你的 AI 助理 —— 输入 q 退出\n")
  worker.start()

  try:
    while True:
      try:
        query = input(PROMPT).strip()
      except (EOFError, KeyboardInterrupt):
        break

      if query.lower() in {"q", "exit"}:
        break
      if not query:
        continue

      reply = run_turn(query)
      print(f"\n{reply}\n", flush=True)
      _speak_reply(reply)
  finally:
    stop.set()
    worker.join(timeout=1)


if __name__ == "__main__":
  main()
