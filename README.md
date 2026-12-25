# astrbot_plugin_danta_kb（danta 书库整合版）

把 danta 本地书库打包成一个 AstrBot 插件：装进 AstrBot 即用，不需要另外部署 daemon 或安装 danta 仓库。

- 给模型四个工具：`kb_search` / `kb_read` / `kb_collections` / `kb_ingest`，回答带书名与页码出处
- 内置本地书库 daemon 与管理面板（书库 / 试检索 / 集合 / 上传 / 配置 / 备份 / 账号）
- 首次启动自动建独立 venv、装依赖、生成配置、拉起 daemon，并创建桌面快捷方式「蛋挞书库」
- 版本：0.1.0

## 环境要求

- AstrBot v4.x，运行 AstrBot 的 Python 3.10+（已验证 3.12）
- Windows 10/11（桌面快捷方式、MinerU 路径探测按 Windows 写；其它系统核心功能可用但快捷方式会跳过）
- 首次启动需联网装 Python 依赖（默认清华 PyPI 镜像，可用 `pip_index_url` 改），磁盘约 300 MB
- 嵌入后端二选一：SiliconFlow API Key（默认）或本机 Ollama
- 扫描版 PDF 需要本机已装 [MinerU](https://github.com/opendatalab/MinerU)（`mineru --version` 可运行）；纯文本类 PDF/EPUB/TXT/MD/DOCX/HTML 不需要

## 安装

1. 把 `astrbot_plugin_danta_kb/` 整个目录放到 AstrBot 的 `data/plugins/` 下（或解压本压缩包到 `data/plugins/`）。
2. 重启 AstrBot，在插件管理里确认 `astrbot_plugin_danta_kb` 已加载。
3. 打开插件配置，按需填写：
   - `embed_mode`：`siliconflow`（默认）或 `ollama`
   - `embed_mode=siliconflow` 时填 `siliconflow_api_key`（会写入书库数据目录的 `.env`，变量名 `SILICONFLOW_API_KEY`）
   - `embed_mode=ollama` 时确认 `ollama_base_url` / `ollama_model`（默认 `http://127.0.0.1:11434/v1`、`bge-m3`，需先 `ollama pull bge-m3`）
   - 扫描件用 `ocr_backend=mineru`（默认）时，若 MinerU 不在默认位置，填 `ocr_mineru_exe`
4. 保存后重启 AstrBot（或等待下次启动），首次启动会在后台装依赖并拉起 daemon；工具调用在初始化完成前会回复「书库正在初始化…」。

首次启动会自动完成：

| 步骤 | 说明 |
| --- | --- |
| 建 venv | 默认 `data/plugin_data/astrbot_plugin_danta_kb/venv`，可用 `venv_dir` 改到别的可执行目录 |
| 装依赖 | `httpx`、`ruamel.yaml`、`numpy`、`pymupdf`、`pypdf`（按 `vendor/requirements.txt` 的哈希判断是否重装） |
| 生成配置 | 书库数据目录 `data/plugin_data/astrbot_plugin_danta_kb/home/`（可用 `data_home` 指向已有 danta 数据目录），生成 `config.yaml` 与 `.env`；已有 `config.yaml` 不会覆盖 |
| 起 daemon | `127.0.0.1:<daemon_port>`，默认 8931；token 自动生成在 `<home>/.runtime/token` |
| 同步管理员 | 把 AstrBot 全局配置 `admins_id` 并入 daemon 的 `platforms.qqbot.extra.allow_admin_from`（只增不删，可用 `sync_astrbot_admins` 关闭） |
| 起 OCR 服务 | `ocr_backend` 为 `mineru`/`auto` 且找到 MinerU 时，自动 `mineru server start`（模型源 `modelscope`） |
| 桌面快捷方式 | Windows 下创建 `桌面\蛋挞书库.lnk` → `http://127.0.0.1:<daemon_port>/panel`（`create_desktop_shortcut` 可关） |

## 配置项

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enable` | `true` | 总开关 |
| `daemon_port` | `8931` | daemon 端口，只监听 127.0.0.1 |
| `data_home` | 空 | 书库数据目录；空 = `data/plugin_data/astrbot_plugin_danta_kb/home`；指向已有 danta-data 可复用旧书库 |
| `venv_dir` | 空 | 插件独立 venv 目录；空 = `data/plugin_data/astrbot_plugin_danta_kb/venv`；若该目录无法执行 python，改到可执行目录 |
| `pip_index_url` | 清华镜像 | 首次装依赖用 |
| `auto_start` | `true` | AstrBot 启动时自动拉起 daemon |
| `sync_astrbot_admins` | `true` | 同步 AstrBot 管理员为书库管理员 |
| `embed_mode` | `siliconflow` | 嵌入后端：`siliconflow` / `ollama` |
| `siliconflow_api_key` | 空 | SiliconFlow Key；未填时检索退化为关键词（BM25），向量检索不可用 |
| `ollama_base_url` | `http://127.0.0.1:11434/v1` | `embed_mode=ollama` 时的 Ollama 地址 |
| `ollama_model` | `bge-m3` | `embed_mode=ollama` 时的模型名（须与建库时一致） |
| `allow_ingest` | `false` | 是否允许模型调用 `kb_ingest` 入库；即使开启，daemon 仍只放行管理员或上传名单 |
| `create_desktop_shortcut` | `true` | 是否创建桌面「蛋挞书库」快捷方式 |
| `ocr_backend` | `mineru` | 扫描件 OCR 后端：`mineru` / `paddle` / `auto`（不使用 tesseract） |
| `ocr_mineru_exe` | 空 | MinerU 可执行文件路径；空则读 `MINERU_EXE` 再探测常见位置 |
| `ocr_paddle_python` | 空 | PaddleOCR 独立 venv 的 python；空 = `data/plugin_data/astrbot_plugin_danta_kb/paddle-venv/Scripts/python.exe` |
| `ocr_lang` | `chi_sim` | PaddleOCR 语种提示（如 `chi_sim` / `rus` / `deu` / `eng`） |
| `timeout` | `30` | 检索/读取超时（秒） |
| `ingest_timeout` | `600` | 入库超时（秒） |

`ocr_backend` 说明：`mineru` 适合中文/英文扫描件（MinerU 4 的 flash 档只带中英模型）；`paddle` 走 PaddleOCR 多语种模型（需自行准备独立 venv 并安装 `paddleocr`、`paddlepaddle<3.3`，本插件暂不自动安装）；`auto` 中英走 MinerU、其他语种走 PaddleOCR（两者都要就绪）。

## 使用

- **问答**：直接问模型书库里的问题，模型会调 `kb_search` / `kb_read`，回答带《书名》与页码/块号。
- **管理员命令**（需要 AstrBot 管理员权限）：
  - `/danta status`：daemon、初始化状态、OCR、书库规模、面板地址
  - `/danta doctor`：逐项体检（config / venv / 依赖 / daemon / token / MinerU / 嵌入模型 / 快捷方式）
  - `/danta panel`：返回面板地址
  - `/danta restart`：重启 daemon
- **管理面板**：`http://127.0.0.1:<daemon_port>/panel`（书库、试检索、集合、上传、上传名单、配置、备份、账号）。仅监听本机回环，AstrBot 跑在服务器上的需自行做 SSH 隧道；面板写操作需要 daemon token 或登录会话。
- **权限**：集合默认 `access=allowlist`（所有提问者可见）；`admin` 集合仅管理员（AstrBot 管理员自动并入，面板里也能加）；`groups` 按 `group_categories` 分组可见。上传名单在面板「上传者与配额」维护，`kb_ingest` 还受 `allow_ingest` 开关控制。

## 数据与隐私

- 所有书库数据、配置、token、日志都在 `data_home`（默认 `data/plugin_data/astrbot_plugin_danta_kb/home/`）与 venv 目录里，**插件目录本身不保存任何用户数据**，升级/重装插件不会丢书。
- `.env` 权限 0600；token 在 `<home>/.runtime/token`；daemon 只监听 127.0.0.1。
- 本插件源码不含任何个人路径、密钥、账号或书库内容；`vendor/` 内嵌的是 danta-core 与 plugins/kb 的通用代码。

## 常见问题

- **一直提示「书库正在初始化」**：首次要建 venv + 装依赖（1–3 分钟），看 AstrBot 日志里的 `danta_kb(integrated)` 行；失败会在 `/danta status` 显示原因。
- **`/danta doctor` 里 daemon 失败**：看 `<home>/.runtime/daemon.log` 尾部；端口被占就改 `daemon_port`。
- **建 venv 失败（code 5 / 无法执行）**：当前 `data/plugin_data` 目录不允许执行 python 时，用 `venv_dir` 指到别的目录（如 `C:\Users\<你>\AppData\Local\danta-kb\venv`）。
- **扫描件入库失败**：确认 MinerU 可安装可运行，`/danta doctor` 看 MinerU 可执行文件/服务两项；`mineru server start` 首次启动可能需要几十秒。
- **检索只走关键词 / 嵌入模型未初始化**：检查 `siliconflow_api_key`（或 Ollama 是否在跑、模型是否已 pull），改完重启 daemon（`/danta restart`）。
- **面板打不开**：确认地址是本机 `127.0.0.1:<daemon_port>/panel`；远程 AstrBot 需要隧道。
- **升级**：替换插件目录后重启 AstrBot；`home/` 与 venv 会保留，依赖按 requirements 哈希自动判断是否重装。

## 许可与致谢

本插件内嵌 [danta](https://github.com/The-Putrilov/danta) 项目的 `danta-core` 与 `plugins/kb` 代码，遵循 MIT 许可（见 `vendor/LICENSE`，Copyright (c) 2026 Danta contributors）。
