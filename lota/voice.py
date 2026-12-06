"""用本机 Breeze TTS 2 播报最终回复。"""

import os
import sys
from functools import cache
from importlib import import_module
from pathlib import Path


BREEZE_MODEL = "mlx-community/Breeze-TTS-2-mlx-4bit"
MACBOOK_SPEAKERS = {"MacBook Pro扬声器", "MacBook Pro Speakers"}
PORTAUDIO_INTERNAL_ERROR = -9986


@cache
def _load_model():
  """加载 Breeze 4-bit 模型，并在本次会话中复用。

  Returns:
      MLX Audio 的 Breeze 语音模型。

  Raises:
      ImportError: 未安装语音依赖。
  """
  return import_module("mlx_audio.tts.utils").load_model(BREEZE_MODEL)


def speak(text: str) -> None:
  """用本地参考音频和台词边合成边播放。

  只使用 MacBook Pro 内置扬声器。遇到 PortAudio 内部错误时，
  刷新音频设备并重试一次。

  Args:
      text: 要播报的最终回复。

  Raises:
      ValueError: 未配置参考音频或对应台词。
      FileNotFoundError: 找不到参考音频。
      ImportError: 未安装语音依赖。
      RuntimeError: 找不到内置扬声器，或模型没有生成音频。
      sounddevice.PortAudioError: 音频输出失败且未能恢复。
  """
  ref_path = os.getenv("LOTA_VOICE_REFERENCE", "").strip()
  ref_text = os.getenv("LOTA_VOICE_TRANSCRIPT", "").strip()
  if not ref_path or not ref_text:
    raise ValueError(
      "请在 .env 设置 LOTA_VOICE_REFERENCE 和 LOTA_VOICE_TRANSCRIPT"
    )

  reference = Path(ref_path).expanduser()
  if not reference.is_file():
    raise FileNotFoundError(f"找不到参考音频：{reference}")

  sounddevice = import_module("sounddevice")
  try:
    _play(text, reference, ref_text)
  except sounddevice.PortAudioError as exc:
    if exc.args[1:2] != (PORTAUDIO_INTERNAL_ERROR,):
      raise
    print(
      f"[voice] 音频输出异常：{exc}；正在刷新设备并重试一次",
      file=sys.stderr,
      flush=True,
    )
    # 旧流已关闭；重启 PortAudio 后重新查找内置扬声器。
    sounddevice._terminate()
    sounddevice._initialize()
    _play(text, reference, ref_text)


def _play(text: str, reference: Path, ref_text: str) -> None:
  """流式播放一次，结束或失败时关闭当前音频流。

  Args:
      text: 要播报的最终回复。
      reference: 本地参考音频路径。
      ref_text: 参考音频对应的台词。
  """
  sounddevice = import_module("sounddevice")
  for device in sounddevice.query_devices():
    if device["name"] in MACBOOK_SPEAKERS and device["max_output_channels"]:
      # AudioPlayer 不接受设备参数；这里只改本进程的输出默认值。
      sounddevice.default.device["output"] = device["index"]
      break
  else:
    raise RuntimeError("找不到 MacBook Pro 内置扬声器，已跳过播报")

  zeros = import_module("mlx.core").zeros
  audio_player = import_module("mlx_audio.tts.audio_player").AudioPlayer

  model = _load_model()
  player = audio_player(sample_rate=model.sample_rate)
  player.min_buffer_seconds = 0.35
  has_audio = False
  try:
    for result in model.generate(
      text=text,
      ref_audio=str(reference),
      ref_text=ref_text,
      stream=True,
      streaming_interval=0.5,
      verbose=False,
    ):
      if result.audio.size:
        player.queue_audio(result.audio)
        has_audio = True
    if not has_audio:
      raise RuntimeError("Breeze 没有生成音频")
    player.queue_audio(zeros((model.sample_rate // 2,)))
    player.wait_for_drain()
  finally:
    player.flush()
