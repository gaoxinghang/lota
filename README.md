# Lota

Lota 是一个基于 LangChain 的本地助手。默认在终端里对话，也能在程序运行时执行定时任务。
网页、Handy 语音输入和语音播报可以分别开启。

## 快速开始

**1. 安装。** 在项目根目录使用 Python 3.12 或更新版本：

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
cp -n .env.example .env
```

**2. 配置模型。** 打开 `.env`，填写你使用的 OpenAI 或兼容服务的连接信息：

| 配置 | 填什么 |
| --- | --- |
| `MODEL_ID` | 服务提供的模型名，模型需支持工具调用 |
| `API_KEY` | 服务的 API 密钥 |
| `BASE_URL` | 服务的 API 地址；OpenAI 官方为 `https://api.openai.com/v1` |

**3. 开始对话。** 在交互终端中进入项目根目录，运行 `lota`。
不支持管道或重定向标准输入、输出。看到 `[输入]` 后打字，按回车发送。
可以先试一句「列出当前目录的 Markdown 文件」。按 `Ctrl+C` 退出。

> Lota 可以执行 Shell 命令，且不会逐次请求确认。初次使用建议在隔离环境里试用，
> 详见[安全与隐私](#安全与隐私)。

## 默认功能

### 终端对话

Lota 按收到的顺序处理消息。模型需要工具时，Lota 会执行工具、把结果交回模型，
最后在终端显示回复。终端、网页、Handy 和定时任务共用同一段对话历史；
换输入方式不会开启新会话。

处理消息时按 `Esc` 可取消当前回合，其他排队消息照常处理。
已经启动的工具不保证停止，产生的改动也不会回滚。

### 定时任务

直接在对话里说「每天早上 9 点提醒我喝水」「看看我有哪些定时任务」或「取消喝水提醒」。
不需要额外安装依赖或加启动参数。

计划保存在当前目录的 `.cron.json`。从同一目录重启后会恢复计划；
**退出 Lota 后不会触发，错过的任务不会补跑。**

## 可选功能

在安装 Lota 的同一个 Python 环境里操作。开关可以组合，例如 `lota --handy --speak`。

| 功能 | 额外安装 | 启动 |
| --- | --- | --- |
| 网页输入 | `pip install '.[web]'` | `lota --web` |
| Handy 语音输入 | 安装 Handy 应用，无需额外 Python 包 | `lota --handy` |
| 本地语音播报 | `pip install '.[voice]'` | `lota --speak` |

### 网页输入

安装网页依赖后，在 `.env` 中填写 `LOTA_WEB_PASSWORD`，建议使用长随机密码。
运行 `lota --web`，打开 <http://[::1]:8765/>，输入密码后即可对话。
同一浏览器用同一地址访问，登录后 7 天内刷新或重新打开页面无需再次输入密码。
这 7 天从登录成功时算起，不会因访问而续期；重启 Lota、清除 Cookie 或到期后需要重新登录。
刷新页面会清空网页显示，但不会清除 Lota 的对话历史。
`lota --web` 仅在 IPv6 上监听 TCP `8765`，HTTP 不加密密码和对话。

从公网访问时，使用 `http://[<电脑的公网 IPv6>]:8765/`，方括号不能省略。
访问设备也需要 IPv6。通常不需要端口转发，但路由器和电脑的防火墙要允许入站。

### Handy 语音输入（macOS）

流程是：**按住快捷键说话 → Handy 本机转写 → 钩子把文字送给 Lota → 终端显示回复。**

1. 安装 [Handy](https://github.com/cjpais/Handy)，选择本地转写模型，开启「按住说话」，
   例如把快捷键设为 `Fn`。将粘贴方式设为「无（None）」，避免文字被粘贴到当前窗口。
2. 在已激活的 Lota Python 环境里运行以下命令，创建转写钩子。已有钩子不会被覆盖。

   ```sh
   hooks="$HOME/Library/Application Support/com.pais.handy/hooks"
   mkdir -p "$hooks"
   (
     set -C
     cat > "$hooks/transcription" <<EOF
   #!/bin/sh
   exec "$(command -v python)" -c \\
     'from lota.inputs.handy import forward_transcription; forward_transcription()'
   EOF
   ) && chmod +x "$hooks/transcription"
   ```

3. 在项目根目录运行 `lota --handy`。按住快捷键说话，松开后在 Lota 的终端看转写和回复。
   想同时听到回复，请配置下面的播报功能，再用 `lota --handy --speak` 启动。

### 本地语音播报

当前播报需要 Apple Silicon Mac，并且只使用 MacBook Pro 内置扬声器。

1. 安装依赖：`python -m pip install '.[voice]'`。
2. 在 `.env` 中填写 `LOTA_VOICE_REFERENCE`（本地参考 WAV 路径）和
   `LOTA_VOICE_TRANSCRIPT`（该录音的逐字台词）。
3. 运行 `lota --speak`，发送一条消息。先看到文字回复，再听到语音。
   播报时按 `Ctrl+C` 只停止本次播报，不退出 Lota。

首次播报可能下载 Breeze TTS 2 权重，语音在本机合成。模型权重仅限研究和非商业用途。

## 扩展能力

- **内置工具**：可读写文件、执行 Shell、查天气和联网搜索。天气工具需要经纬度；
  联网搜索需在 `.env` 填写 [Tavily](https://app.tavily.com/) 提供的 `TAVILY_API_KEY`，
  然后重启 Lota。
- **技能**：把用法说明放在 `skills/<名称>/SKILL.md`，在 YAML 头部填写 `name` 和
  `description`，然后重启 Lota。参考[代码审查技能](skills/code-review/SKILL.md)，
  可以直接说「请先加载 code-review 技能，再审查当前改动」。
- **长期记忆**：Lota 会尝试从对话中提取长期偏好，保存在当前目录的 `.memory/`，
  后续对话可能会用到。重启后不会恢复完整聊天记录。

### MCP 工具

MCP 随基础安装提供。把服务配置写到项目根目录的 `mcp.json`，在每个服务的 `tools`
列表里只开放需要的工具。Lota 启动时会自动连接，无需额外开关；改配置后要重启。

例如，要用 Playwright 控制已打开的 Chrome：

1. 准备 Node.js 20+，在当前 Chrome 个人资料中启用 Playwright MCP Bridge 扩展。
2. 从扩展获取连接令牌，在启动 Lota 的终端设置 `PLAYWRIGHT_MCP_EXTENSION_TOKEN`，
   不要把令牌写进配置文件。
3. 把 [`mcp.json.example`](mcp.json.example) 复制为 `mcp.json`；已有配置就合并
   `playwright` 项。保持 Chrome 打开，启动 Lota，试着说「用 Playwright 打开
   example.com，告诉我页面标题」。

Playwright 会复用 Chrome 的登录状态。只连接可信的 MCP 服务，不要开放不需要的工具。

## 安全与隐私

- **没有沙箱。** Lota 用当前用户权限执行模型生成的 Shell 命令，内置过滤规则不能代替隔离。
  不要用管理员权限运行，也不要把网页、工具或定时任务交给不信任的人配置。
- **本地语音不等于离线对话。** Handy 音频在本机转写、播报也在本机合成，但输入文字、
  相关记忆和工具结果可能会发给配置的模型服务。使用搜索或天气工具时，请求也会发给相应服务。
- **留意本地记录。** `.memory/`、`.transcripts/`、`.task_outputs/` 和 `.cron.json`
  都可能包含敏感内容。不要把这些目录、文件或 `.env` 提交到 Git。

## 开发

| 路径 | 负责什么 |
| --- | --- |
| [`lota/main.py`](lota/main.py) | 启动所选功能、消费消息队列、显示和播报回复 |
| [`lota/inputs/`](lota/inputs/) | 接收终端、网页、Handy 和定时消息 |
| [`lota/agent.py`](lota/agent.py) | 组装模型、工具和中间件 |
| [`lota/tools/`](lota/tools/) | 内置工具和 MCP 接入 |
| [`lota/middleware/`](lota/middleware/) | 工具日志、权限检查、上下文压缩和长期记忆 |

测试不调用模型 API，也不需要下载播报模型：

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

未安装网页依赖时会自动跳过网页测试。要一起跑网页测试，先执行
`python -m pip install -e '.[web]'`。
