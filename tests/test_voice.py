"""离线验证语音片段的播放顺序和资源清理。"""

import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from lota.voice import speak


class PortAudioError(Exception):
  """模拟 sounddevice 的 PortAudio 异常。"""


class VoiceTest(unittest.TestCase):
  """用假的 Breeze 模型和播放器验证流式播报。"""

  def setUp(self):
    """配置测试参考音频并替换模型和播放器。"""
    directory = self.enterContext(TemporaryDirectory())
    self.reference = Path(directory) / "reference.wav"
    self.reference.touch()
    self.enterContext(patch.dict("os.environ", {
      "LOTA_VOICE_REFERENCE": str(self.reference),
      "LOTA_VOICE_TRANSCRIPT": "参考台词",
    }))
    self.model = Mock(sample_rate=24000)
    self.player = Mock()
    self.player_factory = Mock(return_value=self.player)
    self.zeros = Mock()
    self.external_speaker = {
      "name": "MI Audio", "max_output_channels": 2, "index": 0,
    }
    self.builtin_speaker = {
      "name": "MacBook Pro扬声器", "max_output_channels": 2, "index": 2,
    }
    self.sounddevice = SimpleNamespace(
      PortAudioError=PortAudioError,
      default=SimpleNamespace(device={"output": 0}),
      query_devices=Mock(
        return_value=[self.external_speaker, self.builtin_speaker],
      ),
      _terminate=Mock(),
      _initialize=Mock(),
    )
    self.enterContext(patch("lota.voice._load_model", return_value=self.model))
    self.enterContext(patch.dict(sys.modules, {
      "mlx.core": SimpleNamespace(zeros=self.zeros),
      "mlx_audio.tts.audio_player": SimpleNamespace(
        AudioPlayer=self.player_factory,
      ),
      "sounddevice": self.sounddevice,
    }))


  def test_chunks_are_queued_before_generation_finishes(self):
    """第一块立即入队；末尾加半秒静音后等待播放结束。"""
    first = SimpleNamespace(size=100)
    second = SimpleNamespace(size=50)

    def generate(**kwargs):
      """产出两块音频，并检查第一块在生成结束前已入队。"""
      self.assertTrue(kwargs["stream"])
      self.assertEqual(self.sounddevice.default.device["output"], 2)
      self.assertEqual(kwargs["ref_audio"], str(self.reference))
      self.assertEqual(kwargs["ref_text"], "参考台词")
      yield SimpleNamespace(audio=first)
      self.player.queue_audio.assert_called_once_with(first)
      self.player.wait_for_drain.assert_not_called()
      yield SimpleNamespace(audio=second)

    self.model.generate.side_effect = generate
    speak("你好")

    self.player_factory.assert_called_once_with(sample_rate=24000)
    self.zeros.assert_called_once_with((12000,))
    self.assertEqual(self.player.mock_calls, [
      call.queue_audio(first),
      call.queue_audio(second),
      call.queue_audio(self.zeros.return_value),
      call.wait_for_drain(),
      call.flush(),
    ])
    self.sounddevice._terminate.assert_not_called()
    self.sounddevice._initialize.assert_not_called()


  def test_missing_builtin_speaker_does_not_use_external_speaker(self):
    """没有内置扬声器时跳过播报，不创建播放器。"""
    self.sounddevice.query_devices.return_value = [self.external_speaker]

    with self.assertRaisesRegex(RuntimeError, "找不到 MacBook Pro 内置扬声器"):
      speak("你好")

    self.player_factory.assert_not_called()
    self.sounddevice._terminate.assert_not_called()


  def test_portaudio_internal_error_refreshes_devices_and_retries(self):
    """打印首个错误，关闭旧流并刷新设备后重新播报。"""
    audio = SimpleNamespace(size=100)
    self.model.generate.return_value = [SimpleNamespace(audio=audio)]
    self.player.queue_audio.side_effect = PortAudioError("打开声卡失败", -9986)
    retry_player = Mock()
    self.player_factory.side_effect = [self.player, retry_player]
    self.sounddevice.query_devices.side_effect = [
      [self.external_speaker, self.builtin_speaker],
      [self.external_speaker, {
        **self.builtin_speaker, "name": "MacBook Pro Speakers", "index": 4,
      }],
    ]

    order = Mock()
    order.attach_mock(self.sounddevice.query_devices, "query_devices")
    order.attach_mock(self.player_factory, "new_player")
    order.attach_mock(self.player.flush, "flush")
    order.attach_mock(self.sounddevice._terminate, "terminate")
    order.attach_mock(self.sounddevice._initialize, "initialize")
    output = StringIO()
    with redirect_stderr(output):
      speak("你好")

    self.assertIn("打开声卡失败", output.getvalue())
    self.assertEqual(order.mock_calls, [
      call.query_devices(),
      call.new_player(sample_rate=24000),
      call.flush(),
      call.terminate(),
      call.initialize(),
      call.query_devices(),
      call.new_player(sample_rate=24000),
    ])
    self.assertEqual(self.sounddevice.default.device["output"], 4)
    retry_player.queue_audio.assert_any_call(audio)
    retry_player.wait_for_drain.assert_called_once_with()
    retry_player.flush.assert_called_once_with()


  def test_portaudio_internal_error_retries_only_once(self):
    """重试仍失败时向上报告，不再次刷新或重试。"""
    self.model.generate.return_value = [
      SimpleNamespace(audio=SimpleNamespace(size=100)),
    ]
    first_error = PortAudioError("首次失败", -9986)
    retry_error = PortAudioError("重试失败", -9986)
    self.player.queue_audio.side_effect = [first_error, retry_error]

    with redirect_stderr(StringIO()), self.assertRaises(PortAudioError) as err:
      speak("你好")

    self.assertIs(err.exception, retry_error)
    self.sounddevice._terminate.assert_called_once_with()
    self.sounddevice._initialize.assert_called_once_with()
    self.assertEqual(self.player_factory.call_count, 2)


  def test_other_portaudio_error_does_not_refresh_devices(self):
    """其他音频错误直接向上报告，不刷新设备。"""
    self.model.generate.return_value = [
      SimpleNamespace(audio=SimpleNamespace(size=100)),
    ]
    error = PortAudioError("其他声卡错误", -9997)
    self.player.queue_audio.side_effect = error

    with self.assertRaises(PortAudioError) as err:
      speak("你好")

    self.assertIs(err.exception, error)
    self.sounddevice._terminate.assert_not_called()
    self.sounddevice._initialize.assert_not_called()
    self.player_factory.assert_called_once_with(sample_rate=24000)


  def test_interrupt_flushes_partial_playback(self):
    """生成被打断时丢弃未播完的音频，不尝试继续播放。"""
    def generate(**kwargs):
      """模拟在首块音频产出之后中断。"""
      yield SimpleNamespace(audio=SimpleNamespace(size=100))
      raise KeyboardInterrupt

    self.model.generate.side_effect = generate
    with self.assertRaises(KeyboardInterrupt):
      speak("你好")
    self.zeros.assert_not_called()
    self.player.wait_for_drain.assert_not_called()
    self.player.flush.assert_called_once_with()
