# lota

基于 LangChain 的本地助手，默认支持终端对话和定时计划。支持工具调用、MCP、
按需技能加载和跨会话记忆，也可按需启用网页、Handy 语音输入和语音播报。

模型决定是否调用工具，`create_agent` 负责分发工具并回传结果；
没有工具调用就结束本轮。工具日志和权限检查通过 `wrap_tool_call` 中间件接入。

## 文件结构

- `lota/model.py`：读取配置，通过 `init_chat_model` 创建模型。
- `lota/tools/`：Shell（`shell.py`）、文件（`files.py`）、
  技能（`skills.py`）、定时计划（`cron.py`）、天气（`weather.py`）
  和联网搜索（`search.py`）。`mcp.py` 负责发现和接入 MCP 工具。
- `lota/middleware/`：工具日志、权限检查、四步上下文压缩和长期记忆。
- `lota/workspace.py`：保存启动时的工作目录。
- `lota/middleware/memory/`：s09 的记忆存储、召回、提取和整理。
- `lota/agent.py`：通过 `create_agent` 注册工具和中间件，配置串行执行。
- `lota/main.py`：解析启动选项，消费消息队列，按顺序执行 Agent 回合。
- `lota/inputs/terminal.py`：把终端键盘输入放入队列。
- `lota/inputs/web.py`：接收网页输入并提供回复查询，页面在 `lota/chat.html`。
- `lota/inputs/handy.py`：通过本机 Unix socket 接收 Handy 语音转写。
- `lota/inputs/cron.py`：检查到期计划并入队，计划由 `lota/tools/cron.py` 管理。
- `lota/voice.py`：用 Breeze TTS 2 在本机播报最终回复。

建议按以上顺序阅读。

## 快速开始

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
cp .env.example .env
```

聊天模型使用 OpenAI 协议，支持 OpenAI 官方及兼容服务。
`requirements.txt` 已包含 `langchain-openai`，无需另行安装集成包。

然后填写 `.env`：

| 配置项 | 含义 |
| --- | --- |
| `MODEL_ID` | 该服务中支持工具调用的模型名称，必填 |
| `API_KEY` | 必填，作为 `api_key` 传给集成包 |
| `BASE_URL` | 必填，作为 `base_url` 传给集成包 |

请在项目根目录运行，程序读取当前目录的 `.env`，不展开变量引用。
配置直接传给 LangChain，不做额外校验；缺失值的处理由集成包决定，
可能使用其默认配置或环境变量，也可能报错。
使用兼容服务时，填写其 `BASE_URL`、密钥及模型名称，
并确保服务支持 OpenAI 格式的工具调用。

运行 `lota` 后，默认接收终端输入并检查定时计划，不监听网页或 Handy，也不播报。
定时任务和 MCP 的依赖随基础安装提供。以下功能按需安装和开启：

| 功能 | 安装命令 | 启动命令 |
| --- | --- | --- |
| 网页输入 | `pip install '.[web]'` | `lota --web` |
| Handy 语音输入 | 无需额外 Python 包，单独安装和配置 Handy | `lota --handy` |
| 本地语音播报 | `pip install '.[voice]'`（Apple Silicon Mac） | `lota --speak` |

开关可以组合，终端和定时任务始终启用。例如，`pip install '.[web]'` 后运行
`lota --web --handy`，会额外开启网页和 Handy 输入，但不播报。
使用 `lota --help` 查看选项。

## 终端输入

在项目根目录的终端中运行 `lota`，看到 `[输入]` 后打字，按回车发送。
键盘、网页、语音和定时消息都显示为 `[输入] 文字`，回复显示为 `[lota] 文字`。
空行会跳过，队满时会提示重新发送。打字时若恰好遇到后台输出，文字可能混在一起。
键盘输入无需配置 Handy。回复先显示在终端；只有指定 `--speak` 且配置好
Breeze 才会播报。

要用语音交互，再按下面的说明配置 Breeze 和 Handy。

## 网页输入

安装 `pip install '.[web]'` 后，运行 `lota --web`，在本机浏览器打开
<http://127.0.0.1:8765/>。MCP 会间接安装 Uvicorn，但仅安装它不会开启网页。
手机可通过已配置的 Tailscale Serve 地址打开同一页面。
发送后网页会等待电脑回复；回复显示在终端时，也会出现在发送消息的网页，
不用等到语音播完。其他输入来源的回复不会出现在网页上。
播报期间也可以提交下一条；队满时请稍后重试。
网页对话不会保存到浏览器，刷新页面会清空当前显示；退出 Lota 会关闭网页服务。

网页只监听本机回环地址，没有登录验证。本机其他进程也能提交提示词，
不要把这个端口转发到局域网或公网。

## 本地语音播报

Apple Silicon Mac 可在同一个 Python 环境中安装语音依赖：

```sh
python -m pip install '.[voice]'
```

在项目的 `.env` 中填写 `LOTA_VOICE_REFERENCE`（本地参考 WAV 路径，
支持 `~`）和 `LOTA_VOICE_TRANSCRIPT`（参考音频的逐字台词），然后运行 `lota --speak`。
此开关不启用语音输入。

Breeze TTS 2 的 MLX 4-bit 权重首次使用时可能需要从 Hugging Face 下载。
之后在本机合成，参考音频不会作为语音请求发送到云端。模型在第一次
播报时加载，后续复用。回复边合成边播放，不播工具日志。定时任务的结果同样
播报。Lota 只用 MacBook Pro 内置扬声器，不跟随系统默认输出；找不到内置
扬声器就跳过播报。播报失败会记录错误，不影响后续对话。
模型权重仅限研究和非商业用途。

## 语音输入（Handy）

1. 在 [Handy][handy] 选择本地转写模型，开启按住说话，快捷键设为 `Fn`，
   并把粘贴方式设为「无（None）」。
2. 在刚才安装 lota 的 Python 环境里运行以下命令，创建 Handy 转写钩子。
   如果之前链接到了 `lota-transcription`，先移走旧链接，再创建新钩子。
   如果已有钩子从 `lota.main` 导入，请改成从 `lota.inputs.handy` 导入。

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

3. 在项目根目录运行 `lota --handy`。看到「你好呀 我是 lota~」后，
   按住 `Fn` 说话，松开后在终端看回复。终端显示转写文字、最终回复和日志；
   工具调用不需要在终端审批。想听回复就再加 `--speak`。播报时按 `Ctrl+C`
   只停止本次语音，保留文字回复和对话历史；不在播报时按 `Ctrl+C` 退出 Lota。

钩子用 `~/Library/Application Support/lota/voice.sock` 把转写交给语音队列，
不监听网络端口，不向当前窗口粘贴文字。队满或服务未运行时，钩子只输出错误
日志。服务按顺序处理消息，重启后不恢复短期对话。
服务依赖 macOS 用户资源库的访问权限，请勿把 socket 目录指向共享位置。

工具调用不会等待确认，请留意语音识别错误。音频在本机转写，
但转写文字会发送给配置的聊天模型。

## 核心流程

```text
终端输入 / 网页输入 / 语音转写 / 定时任务 → 消息队列 → 模型回复
  ├→ 无工具调用 → 显示回复（可选播报），等待下一轮输入
  └→ 有工具调用 → 执行工具 → 追加工具结果 → 再问模型
```

关键接口：

- `init_chat_model(...)`：创建模型，保留现有连接配置。
- `create_agent(...)`：绑定工具，管理模型调用、工具分发及结果配对。
- `wrap_tool_call`：按顺序执行工具，打印工具名、参数和结果预览；
  权限中间件校验参数，拒绝命中规则的调用并回传错误。
- `await agent.ainvoke({"messages": history})`：运行一轮并返回消息历史。

中文系统提示词由 `create_agent(system_prompt=...)` 配置，不存入对话历史。
提示词包含小秘书 lota 的角色设定、回复风格、技能目录和定时计划说明，
不重复列出工具。用户输入用 `HumanMessage`；每轮结束后用 Agent 返回的
`messages` 更新历史。同批工具依次执行，不并发操作文件。
未知工具、参数校验和常见工具错误会作为工具结果回传，让模型调整调用。

主服务复用一个事件循环，通过 `ainvoke` 逐轮运行 Agent。开启播报后，
每轮会等播报结束再处理下一条消息。同步工具由框架在线程池执行。

模型提供方固定为 `openai`，无需配置 `MODEL_PROVIDER`。
切换 OpenAI 兼容服务只需修改连接配置和模型名称，不改 Agent 配置。

## 工具扩展（s02）

| 工具 | 用途 |
| --- | --- |
| `bash` | 同步执行 Shell 命令 |
| `read_file` | 读取 UTF-8 文本，可用 `limit` 限制返回行数 |
| `write_file` | 写入或覆盖 UTF-8 文本，自动创建父目录 |
| `edit_file` | 精确替换第一处匹配文本，不存在则报错 |
| `glob` | 按模式查找路径，支持 `**` 递归，最多返回 200 条 |
| `get_weather` | 按经纬度查当前天气和从当地今天起的七天预报 |
| `web_search` | 按关键词联网搜索，返回最多五条网页的标题、链接和摘要 |

例如：`get_weather(latitude=34.15111, longitude=108.945)`。
工具只接收坐标，不解析地名。坐标会发送给 [Open-Meteo](https://open-meteo.com/)；
当前天气是模型估算值，个人非商业使用无需天气 API 密钥。

联网搜索需要在 `.env` 中填写 `TAVILY_API_KEY` 并重启 `lota`。
密钥从 [Tavily 控制台](https://app.tavily.com/) 获取；不搜索可留空。
例如问「帮我联网查一下 Python 最新稳定版」。关键词会发给 Tavily，请勿包含敏感信息。

新增工具时，在 `lota/tools/` 定义普通函数或实例方法，再加入
`lota/agent.py` 中 `create_agent` 的 `tools` 列表。框架用函数名作为工具名，
根据签名和类型标注生成参数定义，用文档字符串提供说明，不需要手写 JSON Schema。

## MCP 工具

MCP 随基础安装提供，无需额外安装或指定启动开关。Lota 启动时读取当前工作目录下
的 `mcp.json`；没有配置文件就不连接 MCP 服务。请在项目根目录启动。
`mcpServers` 下可配置多个服务；每项的 `tools` 只列出要提供给模型的工具原名。
注册后的名称形如 `mcp_playwright_browser_snapshot`。同一个服务的会话跨回合
保留，退出时关闭；启动时连不上某个服务会记录警告，不影响其他服务和内置工具。
实际注册的 MCP 工具名会提供给模型，但不会在启动时打印。
修改配置后需重启。

- 本地服务用 `transport: "stdio"`、`command`、`args`，可选 `env`。
- 远程服务用 `transport: "streamable_http"`、`url`，可选 `headers`。
- `env` 和 `headers` 的值可写 `${变量名}`；缺少对应环境变量时跳过该服务。
  不要把密钥直接写进配置。`mcp.json` 里的本地服务会启动子进程，
  只从配置可信的目录启动 Lota。

### Playwright：连接现有 Chrome

先确认 Node.js 20+ 可用、Chrome 正在运行，且当前个人资料已安装并启用
Playwright MCP Bridge 扩展。启动 Lota 的终端需要继承
`PLAYWRIGHT_MCP_EXTENSION_TOKEN`，不用复制到 JSON 文件。

在项目根目录把 [配置示例](mcp.json.example) 复制为本地配置。
`mcp.json` 默认不提交到 Git：

```sh
cp -n mcp.json.example mcp.json
```

如果已有配置，`cp -n` 不会覆盖；把示例里的 `playwright` 项合并到现有
`mcpServers` 即可。重启 Lota 后可以说「用 Playwright 打开 example.com，
告诉我页面标题」。示例使用 `--extension` 连接当前 Chrome，不另开独立浏览器。

**Playwright 会复用当前登录状态。** 示例开放导航和基本页面操作，
调用不会要求二次确认，定时任务也可以调用。页面内容可能进入终端日志和模型请求；
不要用它处理敏感页面，或在用完后从配置中移除 Playwright。

## 权限管线（s03）

日志中间件先打印工具名和完整参数，权限中间件再做 Schema 校验和规则检查。硬拒绝列表沿用原章：
`rm -rf /`、`sudo`、`shutdown`、`reboot`、`mkfs`、`dd if=`、`> /dev/sda`。

另外，这些情况也会直接拒绝：

- `read_file`、`write_file`、`edit_file` 的目标解析后位于工作目录外，
  包括相对越界、绝对越界和指向外部的符号链接。
- `glob` 的模式路径解析后位于工作目录外，例如 `../outside/*.py`。
- Shell 命令匹配 `rm` / `del` 命令位置规则（不区分大小写），
  或包含原章的 `rm `、`> /etc/`、`chmod 777` 子串。

没有命中规则则直接执行。拒绝时回传 `Permission denied.`，仍使用原调用 ID
配对，不影响同批后续工具调用。调用底层工具函数不会经过 Agent 的权限检查。

## 技能加载（s07）

在工作区的 `skills/<技能目录>/SKILL.md` 放置 UTF-8 Markdown，
开头用 YAML 头部声明非空的 `name` 和 `description`：

```markdown
---
name: code-review
description: 审查代码改动并找出回归风险。
---

# 代码审查

先确认改动目标，再检查行为变化和测试覆盖。
```

启动时读取并缓存技能文件，向 Agent 提供名称和简介。
调用 `load_skill(name)` 后，完整的 `SKILL.md` 才作为工具结果
进入当前对话。无效文件和指向技能目录外的文件会跳过；
同名技能按路径排序只保留第一份并发出警告。
修改技能后需要重启语音服务。

可以在本仓库启动 `lota`，说「请先加载 code-review 技能，再审查当前改动」。
加载只返回文本，不执行脚本。简介和加载后的正文会发送给模型，
请只使用可信的技能文件，不要在技能里放凭据等敏感信息。

## 工具结果预算（s08 第一步）

父 Agent 每次调用模型前，只检查最新一批工具结果。文本总量超过
200,000 字符时，从最大的结果开始，把单条超过 30,000 字符的结果转存到
工作区的 `.task_outputs/tool-results/`，消息中只保留相对路径和前 2,000 字符。
降到预算内，或没有符合条件的结果时停止。模型可用 `read_file` 取回原文；
工具调用与结果的配对不变，后续历史保留的是预览。

这一步不会额外调用模型，也不裁剪或总结旧历史。转存文件不会自动清理，
可能包含敏感内容，不应提交到 Git。

## 历史裁剪（s08 第二步）

父 Agent 在转存大工具结果后检查历史条数。达到 50 条时，先把裁剪前
的消息保存到工作区 `.transcripts/`（JSONL），再保留最早 3 条、1 条带
归档路径的提示，以及最近 26 条。工具调用和结果不拆开，所以保留条数
可能超过 30；如果无法缩短历史则跳过。当前用户请求若落在裁掉的中段，
原文会留在归档提示里，重复裁剪也不会丢失当前请求。

这一步不调用模型生成摘要。第一步已经转存的工具结果在归档里仍是预览
和路径，原文继续保存在 `.task_outputs/`。归档文件也不会自动清理。

## 旧工具结果缩短（s08 第三步）

历史裁剪后，父 Agent 按消息的 JSON 字符数估算上下文。超过 50,000
字符时，从最旧的已读工具结果开始，把超过 120 字符的文本转存到
`.task_outputs/tool-results/`，消息只留相对路径。第一步已转存的结果
复用原来的文件。工具消息的 ID 和顺序都不变。

最近 3 条已读结果和本次模型尚未看到的结果不动。降到 40,000 字符，或
没有符合条件的旧结果时就停止。这是字符估算，不是模型 token 上限；
这一步不调用模型生成摘要，也不保证剩余消息一定能放进上下文。

## 历史摘要（s08 第四步）

前三步之后，多条历史消息仍超过 50,000 字符时，先将当前历史归档到
`.transcripts/`，再调用不带工具的模型生成事实摘要。
摘要输入最多 80,000 字符，超出时只送首尾，完整记录仍留在归档中。

摘要成功后，历史替换成一条消息，分别注明当前用户请求原文、摘要和
归档路径；空摘要不替换历史。本步不包含 API 拒绝后的自动压缩重试。

## 跨会话记忆（s09）

`abefore_agent` 用本轮用户输入召回记忆。
如果工作区有 `.memory/MEMORY.md` 索引，就把当前请求和索引中的名称、
简介发给模型，每轮只选一次，最多 5 条。选择失败或返回格式无效时用
关键词匹配；返回空数组表示没有相关记忆。只读取选中的正文，
合计最多 20,000 字符。

`awrap_model_call` 复用本轮召回结果作为背景，不写进聊天历史。
当前用户请求优先于旧记忆。

完成一轮后，`aafter_agent` 把本轮原始输入和最终回复的文本片段
发给无工具的模型，提取有用户原文支持的长期记忆，不发送历史或工具消息。
临时要求、常见凭据格式和重复记录会被过滤，但这不保证识别所有敏感信息。
提取或写入失败不影响答复。

本轮成功新增记忆且总数至少有 10 条时，用无工具的模型整理：
合并同义项，只在有明确依据时更正或移除旧内容。整理输入超过 20,000
字符就跳过，不用部分记录覆盖整库。整份结果校验通过后，先在临时目录
生成新记录和索引，再替换原目录；替换失败时恢复旧目录。
整理期间检测到记录变化则放弃本次替换，不支持多个进程同时写入。

记忆的 `name` 只允许英文字母、数字和下划线（如 `Python_Style2`），
文件名统一转为小写；`memory` 是保留名称。中文和标点可以写在简介或正文里。

## 定时计划（s12）

启动 `lota` 后，Agent 可以用 `schedule_cron`、`list_crons`、`cancel_cron`
登记、查看和取消定时计划。五段式 Cron 表达式必须五个字段全部匹配，例如 `0 9 1 * 1` 只在
1 号恰好是周一时，于 09:00 匹配。

每种已开启的输入各用一个线程，共用一个最多积压 8 条消息的队列。
定时线程约每秒检查一次，队列满时下次再试。主线程按入队顺序交给同一个 Agent，
各输入共用对话历史，回复都先显示；指定 `--speak` 时也会播报。
定时计划保存在项目根目录的 `.cron.json`，默认不提交到 Git。
从同一工作目录重新启动后，原有计划自动恢复；取消的计划和已经入队的
一次性计划不会恢复。周期计划重启后也不会在同一分钟重复入队。

只有服务运行时才会检查定时计划，错过的触发分钟不会补跑。消息队列仍是
临时的，退出时已经入队但还没执行的消息会丢失。执行失败会记录错误，
不会立刻重试。不要在计划里放凭据，也不要加载来历不明的 `.cron.json`，
因为其中的任务提示词会在到点后自动执行。

## 执行边界

- Shell 命令在启动程序时的工作目录执行，每次启动独立子进程；
  不读取终端输入，单次命令中的 `cd` 不会改变后续调用的目录。
- Shell 命令超时为 120 秒，回传输出最多 50000 字符。
  文件读取工具默认不截断；终端日志只显示前 200 字符。
- 上下文压缩按字符估算，不是模型 token 上限；不保证剩余消息一定能放进上下文。
- 权限规则是教学示例，不是完整的 Shell 解析器，会有误判和漏判；命令子串
  黑名单可以绕过，不构成可靠的命令安全检查。Bash 不受文件路径规则限制。
- 没有沙箱；Agent 的框架步数上限为 `sys.maxsize`，避免默认上限提前结束任务。

**程序会执行模型生成的 Shell 命令。请在隔离的测试环境中运行，
不要授予敏感文件或凭据的访问权限。**

## 测试

使用标准库 `unittest`，不调用模型 API；文件操作只在临时目录中进行。
测试模拟 Shell 执行。Agent 集成测试覆盖同批工具顺序、参数校验和错误回传、
结果配对、跨轮历史、技能按需加载，以及定时计划的创建和查看。
MCP 测试使用本地替身服务器验证工具发现、调用和跨回合会话，不连接实际浏览器。
语音服务测试模拟 Handy、交互终端和播报，检查消息接收、顺序和后台故障处理，
并验证网页能在播报结束前拿到对应的回复。
Cron 单元测试使用固定时间验证五字段匹配、同一分钟去重和取消，不依赖真实时钟。

在虚拟环境中安装测试覆盖到的可选依赖再运行。播报测试使用替身，不需要 MLX。

```sh
python -m pip install -e '.[web]'
python -m unittest discover -s tests -v
```

接口说明见 [Models][models]、[Agents][agents] 和 [Middleware][middleware]。

[handy]: https://github.com/cjpais/Handy
[models]: https://docs.langchain.com/oss/python/langchain/models
[agents]: https://docs.langchain.com/oss/python/langchain/agents
[middleware]: https://docs.langchain.com/oss/python/langchain/middleware/custom
