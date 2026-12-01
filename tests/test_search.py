"""离线验证联网搜索工具。"""

import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch
from lota.tools.search import web_search


class SearchTest(unittest.TestCase):
  """检查搜索请求、返回字段及错误边界。"""

  @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
  @patch("lota.tools.search.urlopen")
  def test_search(self, open_url):
    """正确编码关键词并只返回网页结果的必要字段。"""
    row = {"title": "示例", "url": "https://example.org", "content": "摘要"}
    data = {"results": [row] * 6}
    open_url.return_value = BytesIO(json.dumps(data).encode())
    results = web_search(" C++ 入门 ")
    self.assertEqual(results, [
      {"title": "示例", "url": "https://example.org", "snippet": "摘要"}
    ] * 5)
    request, = open_url.call_args.args
    self.assertEqual(request.full_url, "https://api.tavily.com/search")
    self.assertEqual(request.get_method(), "POST")
    self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
    self.assertEqual(json.loads(request.data), {
      "query": "C++ 入门", "search_depth": "basic", "max_results": 5,
    })

    open_url.return_value = BytesIO(b'{"results": []}')
    self.assertEqual(web_search("无匹配"), [])


  @patch.dict(os.environ, {"TAVILY_API_KEY": ""})
  @patch("lota.tools.search.urlopen")
  def test_invalid_query_or_missing_key(self, open_url):
    """查询为空或未配置密钥时不发网络请求。"""
    with self.assertRaisesRegex(ValueError, "关键词"):
      web_search(" ")
    with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
      web_search("Python")
    open_url.assert_not_called()
