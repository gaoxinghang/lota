"""提供本机网页输入，将提示词投递到共享消息队列。"""

from queue import Full, Queue
from uuid import uuid4
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware
from lota.messages import MsgType, QueuedMessage


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>给 Lota 发消息</title>
<h1>给 Lota 发消息</h1>
<form id="form">
  <label for="prompt">提示词</label><br>
  <textarea id="prompt" rows="5" required></textarea><br>
  <button id="send">发送</button>
</form>
<p id="status" role="status"></p>
<script>
  const form = document.querySelector('#form');
  const prompt = document.querySelector('#prompt');
  const send = document.querySelector('#send');
  const status = document.querySelector('#status');
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    send.disabled = true;
    prompt.readOnly = true;
    status.textContent = '发送中…';
    try {
      const response = await fetch('/messages', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: prompt.value}),
      });
      if (response.ok) {
        prompt.value = '';
        status.textContent = '已排队';
      } else {
        const result = await response.json();
        status.textContent = result.detail;
      }
    } catch {
      status.textContent = '未收到确认，请检查服务状态。';
    } finally {
      send.disabled = false;
      prompt.readOnly = false;
      prompt.focus();
    }
  });
</script>
</html>"""


class Prompt(BaseModel):
  """网页提交的提示词。

  Attributes:
      text: 用户输入的原文。
  """

  text: str


def build_web_app(
  messages: Queue[QueuedMessage],
  max_message_bytes: int,
) -> FastAPI:
  """创建网页应用，不启动监听或消费队列。

  Args:
      messages: 主服务用于顺序处理消息的共享队列。
      max_message_bytes: 单条提示词允许的最大 UTF-8 字节数。

  Returns:
      供主服务绑定到本机回环地址的 FastAPI 应用。
  """
  app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
  app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "macbook-pro.tail1bbe2d.ts.net"],
  )

  @app.get("/")
  async def index() -> HTMLResponse:
    """显示提示词输入页。"""
    return HTMLResponse(PAGE)

  @app.post("/messages", status_code=202)
  async def submit(prompt: Prompt, request: Request) -> dict[str, str]:
    """校验提示词并立即回执，不等待 Agent 回复。"""
    media_type = request.headers.get("content-type", "").split(";", 1)[0]
    if media_type.strip().lower() != "application/json":
      raise HTTPException(415, "请使用 application/json 提交")
    if len(prompt.text.encode("utf-8")) > max_message_bytes:
      raise HTTPException(413, "提示词超过长度限制")
    text = prompt.text.strip()
    if not text:
      raise HTTPException(422, "提示词不能为空")

    request_id = uuid4().hex
    try:
      messages.put_nowait(QueuedMessage(text, MsgType.WEB, request_id))
    except Full as exc:
      raise HTTPException(429, "队列已满，请稍后重试") from exc
    return {"request_id": request_id}

  return app
