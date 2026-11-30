"""离线验证 CLI 回合的线程和交互行为。"""

import unittest
from threading import get_ident
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from lota.main import build_run_turn, main


class MainTest(unittest.TestCase):
  """用假 Agent 验证跨轮历史和终端交互。"""

  def test_run_turn_keeps_history_without_reading_input(self):
    """直接执行回合不需要终端输入，后一轮能看到此前历史。"""
    calls = []

    def invoke(state):
      """记录收到的历史，并根据最新请求返回回复。"""
      messages = state["messages"]
      calls.append([message.text for message in messages])
      reply = AIMessage(content=f"reply: {messages[-1].text}")
      return {"messages": [*messages, reply]}

    run_turn = build_run_turn(Mock(invoke=invoke))
    with patch("builtins.input") as terminal_input:
      self.assertEqual(run_turn("first"), "reply: first")
      self.assertEqual(run_turn("second"), "reply: second")

    terminal_input.assert_not_called()
    self.assertEqual(calls, [["first"], ["first", "reply: first", "second"]])


  def test_cli_runs_agent_and_voice_on_caller(self):
    """CLI 在当前线程执行回合，播报中断后仍能继续读输入。"""
    caller = get_ident()

    def invoke(state):
      """验证 CLI 在读输入的线程执行 Agent。"""
      self.assertEqual(get_ident(), caller)
      return {"messages": [AIMessage(content="reply")]}

    def interrupt_voice(text):
      """模拟用户在播报时按下 Ctrl-C。"""
      self.assertEqual(get_ident(), caller)
      raise KeyboardInterrupt

    with (
      patch("lota.main.build_model"),
      patch("lota.main.build_agent", return_value=Mock(invoke=invoke)),
      patch("builtins.input", side_effect=["first", "q"]) as terminal_input,
      patch("builtins.print") as output,
      patch("lota.main.speak", side_effect=interrupt_voice),
    ):
      main()

    output.assert_any_call("[voice] 播报已停止")
    self.assertEqual(terminal_input.call_count, 2)
