"""验证网页密码，将提示词入队并按请求编号回传回复。"""

import socket
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import contextmanager
from importlib.resources import files
from queue import Full, Queue
from secrets import compare_digest, token_urlsafe
from time import monotonic
from uuid import uuid4
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from uvicorn import Config, Server
from lota.messages import (
  MAX_MESSAGE_BYTES, TIMEOUT_SECONDS, MsgType, InputMessage,
)


MAX_WEB_RESULTS = 64
MAX_WEB_SESSIONS = 64
SESSION_COOKIE = "lota_session"
SESSION_SECONDS = 7 * 24 * 60 * 60
WEB_PORT = 8765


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
      处理登录和聊天请求的 FastAPI 应用。
  """
  assets = files("lota") / "res"
  page = (assets / "chat.html").read_text(encoding="utf-8")
  favicon = (assets / "favicon.png").read_bytes()
  authenticated_page = page.replace(
    'data-authenticated="false"', 'data-authenticated="true"', 1,
  )
  expected_password = password.encode("utf-8")
  tokens: dict[str, float] = {}
  replies: dict[str, Future[str | None]] = {}
  app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

  app.mount("/art", StaticFiles(directory=assets / "art"))

  def is_logged_in(request: Request) -> bool:
    """检查 Cookie 是否对应尚未到期的会话。"""
    token = request.cookies.get(SESSION_COOKIE, "")
    expires_at = tokens.get(token)
    return expires_at is not None and monotonic() < expires_at


  async def require_login(request: Request) -> None:
    """拒绝未携带有效会话 Cookie 的聊天请求。"""
    if not is_logged_in(request):
      raise HTTPException(401, "请先输入网页密码")


  @app.get("/")
  async def index(request: Request) -> HTMLResponse:
    """按当前登录状态显示聊天界面或密码表单。"""
    return HTMLResponse(
      authenticated_page if is_logged_in(request) else page,
      headers={"Cache-Control": "no-store"},
    )


  @app.get("/favicon.png")
  async def site_icon() -> Response:
    """返回浏览器标签页图标，无需登录。"""
    return Response(favicon, media_type="image/png")


  @app.post("/login", status_code=204)
  async def login(
    request: Request, password: str = Body(embed=True),
  ) -> Response:
    """核对密码，发放七天内有效的会话 Cookie。"""
    if not compare_digest(password.encode("utf-8"), expected_password):
      raise HTTPException(401, "密码不正确")
    token = token_urlsafe(32)
    tokens[token] = monotonic() + SESSION_SECONDS
    if len(tokens) > MAX_WEB_SESSIONS:
      del tokens[next(iter(tokens))]

    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.set_cookie(
      SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
      secure=request.url.scheme == "https", samesite="strict",
    )
    return response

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
) -> Generator[tuple[Server, list[socket.socket]], None, None]:
  """仅在 IPv4 和 IPv6 回环地址上监听 HTTP 并配置网页服务。

  Args:
      messages: 各输入来源共用的消息队列。
      password: 网页访问密码，调用方须保证非空。

  Yields:
      未启动的网页服务和它的监听 socket 列表。

  Raises:
      OSError: 无法绑定地址或读取网页文件。
  """
  with socket.create_server(("127.0.0.1", WEB_PORT)) as ipv4:
    port = ipv4.getsockname()[1]
    with socket.create_server(("::1", port), family=socket.AF_INET6) as ipv6:
      server = Server(Config(
        build_web_app(messages, MAX_MESSAGE_BYTES, password=password),
        access_log=False, log_config=None, ws="none",
        timeout_graceful_shutdown=TIMEOUT_SECONDS,
      ))
      yield server, [ipv4, ipv6]
