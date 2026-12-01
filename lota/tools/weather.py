"""通过 Open-Meteo 按经纬度查询天气。"""

import json
from urllib.parse import urlencode
from urllib.request import urlopen


def get_weather(latitude: float, longitude: float) -> dict:
  """按经纬度查询当前天气和当地七天预报（含今天），不要猜测坐标。

  Args:
      latitude: 纬度，北纬为正，范围 -90 至 90。
      longitude: 经度，东经为正，范围 -180 至 180。

  Returns:
      Open-Meteo 的当前天气、逐日预报、当地时间和单位。
      weather_code 为 WMO 天气现象代码。

  Raises:
      ValueError: 坐标越界或响应不是有效 JSON。
      OSError: 请求失败或超时。
  """
  if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
    raise ValueError("纬度须在 ±90° 内，经度须在 ±180° 内")

  query = urlencode({
    "latitude": latitude, "longitude": longitude, "timezone": "auto",
    "current": "temperature_2m,weather_code", "forecast_days": 7,
    "daily": "weather_code,temperature_2m_min,temperature_2m_max,"
             "precipitation_probability_max",
  })
  url = f"https://api.open-meteo.com/v1/forecast?{query}"
  with urlopen(url, timeout=10) as response:
    return json.load(response)
