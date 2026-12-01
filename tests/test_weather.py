"""离线验证按坐标查询天气。"""

import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from lota.tools.weather import get_weather


class WeatherTest(unittest.TestCase):
  """验证天气请求和坐标范围。"""

  @patch("lota.tools.weather.urlopen")
  def test_forecast(self, open_url):
    """用指定坐标一次请求当前天气和当地七天预报。"""
    open_url.return_value = BytesIO(b'{"current": {}, "daily": {}}')
    result = get_weather(latitude=34.15111, longitude=108.945)
    self.assertEqual(result, {"current": {}, "daily": {}})
    open_url.assert_called_once()
    url = urlsplit(open_url.call_args.args[0])
    self.assertEqual(url.netloc, "api.open-meteo.com")
    self.assertEqual(url.path, "/v1/forecast")
    params = parse_qs(url.query)
    self.assertEqual(params["latitude"], ["34.15111"])
    self.assertEqual(params["longitude"], ["108.945"])
    self.assertEqual(params["timezone"], ["auto"])
    self.assertEqual(params["forecast_days"], ["7"])
    self.assertIn("temperature_2m", params["current"][0].split(","))
    self.assertIn("precipitation_probability_max", params["daily"][0])


  @patch("lota.tools.weather.urlopen")
  def test_invalid_coordinates(self, open_url):
    """超出经纬度范围时不请求天气服务。"""
    for lat, lon in [(-91, 0), (91, 0), (0, -181), (0, 181)]:
      with self.subTest(lat=lat, lon=lon), self.assertRaises(ValueError):
        get_weather(lat, lon)
    open_url.assert_not_called()
