"""验证网页密码，将提示词入队并按请求编号回传回复。"""

import socket
from collections import deque
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import contextmanager
from importlib.resources import files
from queue import Full, Queue
from secrets import compare_digest, token_urlsafe
from uuid import uuid4
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from uvicorn import Config, Server
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


MAX_WEB_RESULTS = 64
MAX_WEB_SESSIONS = 64
WEB_ADDRESS = ("127.0.0.1", 8765)


def build_web_app(
  messages: Queue[InputMessage],
  max_message_bytes: int,
  *,
  password: str,
) -> FastAPI:
  """创建网页应用，不启动监听或消费队列。

  Args:
      messages: 主服务用于顺序处理消息的共享队列。
      max_message_bytes: 单条提示词允许的最大 UTF-8 字节数。
      password: 网页访问密码，调用方须保证非空。

  Returns:
      供主服务绑定到本机回环地址的 FastAPI 应用。
  """
  page = (files("lota") / "chat.html").read_text(encoding="utf-8")
  expected_password = password.encode("utf-8")
  tokens: deque[str] = deque(maxlen=MAX_WEB_SESSIONS)
  replies: dict[str, Future[str | None]] = {}
  app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
  app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "macbook-pro.tail1bbe2d.ts.net"],
  )

  async def require_login(request: Request) -> None:
    """拒绝未携带有效令牌的聊天请求。"""
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or token not in tokens:
      raise HTTPException(
        401, "请先输入网页密码", headers={"WWW-Authenticate": "Bearer"},
      )

  @app.get("/")
  async def index() -> HTMLResponse:
    """显示网页入口，初始只显示登录表单。"""
    return HTMLResponse(page)

  @app.post("/login")
  async def login(
    response: Response, password: str = Body(embed=True),
  ) -> dict[str, str]:
    """核对密码，为当前页面签发随机令牌。"""
    if not compare_digest(password.encode("utf-8"), expected_password):
      raise HTTPException(401, "密码不正确")
    token = token_urlsafe(32)
    tokens.append(token)
    response.headers["Cache-Control"] = "no-store"
    return {"token": token}

  @app.post("/messages", status_code=202, dependencies=[Depends(require_login)])
  async def submit(
    request: Request, text: str = Body(embed=True),
  ) -> dict[str, str]:
    """校验提示词并立即回执，不等待 Agent 回复。"""
    media_type = request.headers.get("content-type", "").split(";", 1)[0]
    if media_type.strip().lower() != "application/json":
      raise HTTPException(415, "请使用 application/json 提交")
    if len(text.encode("utf-8")) > max_message_bytes:
      raise HTTPException(413, "提示词超过长度限制")
    text = text.strip()
    if not text:
      raise HTTPException(422, "提示词不能为空")

    request_id = uuid4().hex
    reply: Future[str | None] = Future()
    try:
      messages.put_nowait(InputMessage(text, MsgType.WEB, reply))
    except Full as exc:
      raise HTTPException(429, "队列已满，请稍后重试") from exc
    replies[request_id] = reply
    if len(replies) > MAX_WEB_RESULTS:
      del replies[next(iter(replies))]
    return {"request_id": request_id}

  @app.get("/messages/{request_id}", dependencies=[Depends(require_login)])
  async def get_reply(request_id: str, response: Response) -> dict[str, str]:
    """返回指定回合的等待状态、最终回复或失败提示。"""
    response.headers["Cache-Control"] = "no-store"
    reply = replies.get(request_id)
    if reply is None:
      raise HTTPException(
        404, "找不到这条消息，可能是 Lota 已重启或结果不再保留。",
        headers={"Cache-Control": "no-store"},
      )
    if not reply.done():
      return {"status": "pending"}
    text = reply.result()
    if text is None:
      return {"status": "error", "detail": "电脑处理失败，请看 Lota 终端。"}
    return {"status": "done", "reply": text}

  return app


@contextmanager
def open_web_server(
  messages: Queue[InputMessage],
  *,
  password: str,
) -> Generator[tuple[Server, socket.socket], None, None]:
  """绑定本机网页地址并配置网页服务。

  Args:
      messages: 各输入来源共用的消息队列。
      password: 网页访问密码，调用方须保证非空。

  Yields:
      未启动的网页服务和它的监听 socket。

  Raises:
      OSError: 无法绑定地址或读取网页文件。
  """
  with socket.create_server(WEB_ADDRESS) as listener:
    server = Server(Config(
      build_web_app(messages, MAX_MESSAGE_BYTES, password=password),
      access_log=False, log_config=None, ws="none",
      timeout_graceful_shutdown=TIMEOUT_SECONDS,
    ))
    yield server, listener
