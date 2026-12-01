# CrashFever 专项翻译与术语提炼 MCP 工作台

面向 **CrashFever（ALICE 世界观）** 的独立、轻量化、纯 MCP 本地化工具包。

无论你使用哪种支持 MCP 的 AI 客户端（云端模型或本地模型），拉取本仓库即可直接共享使用 CrashFever 翻译词库、日语形态学切词匹配引擎、确定性 QA 守门与本地可视化管理台。

---

## 核心特性

- **纯 MCP 架构**：
  - `cf-translate-mcp`：翻译线 MCP（收件箱扫描、`task_id` 多分组状态机、前置剧情与代号提炼、实时切词匹配、确定性 QA 即时守门、双语产物增量落盘）；
  - `cf-extract-mcp`：术语提炼 MCP（`task_id` 均衡切块、CrashFever 专项去噪提炼、程序自动抓取真实语境）。
  - 纯状态机共 8 个工具（两个服务各 4 个）：`cf-extract-mcp` 提供 `list_extract_tasks` / `init_extract_task` / `next_extract_step` / `submit_extract_step`；`cf-translate-mcp` 提供 `list_translate_tasks` / `init_translate_task` / `next_translate_step` / `submit_translate_step`。
  - `submit_translate_step` 是两阶段统一提交入口，按任务当前状态自动路由剧情档案（`profiling`）与分组译文（`translating`），`units` 遇 QA 硬伤可 `force` 强制写入；任务无独立审校阶段，`translating` 完成即 `completed`。
  - 人机职责边界：草稿审定、翻译词库发布、手动导入与 Git 同步全部在 Web 管理台完成，AI 无法通过 MCP 修改草稿状态或发布到 `data/release/`。
  - 切块领取：`next_extract_step` 最小返回 `prompt` 与 `claim_token`（默认 900 秒 TTL）；`claim_token` 即归属凭证，`submit_extract_step` 回传同一 token 即可核对，不再依赖 `agent_id`。
  - 组级并发：`next_translate_step` 同样按 `agent_id` 给不同子代理分配不同翻译组，`profiling` 阶段全局串行，无空闲组时返回 `waiting`；单代理可省略 `agent_id`。
  - 跨进程写入锁：多个 MCP 子代理（各自独立进程）并发调用时，任务 JSON、staging 批次和 revision 的写操作会通过 `data/runtime/mcp-write.lock` 串行化。
  - 管理台体验：任务卡与命中报告弹窗提供「📂 打开文件夹」；翻译词库分类新增「全部」筛选。
  - 完整 MCP 工具契约：每个工具的预期输入/输出见 [`docs/MCP使用说明.html`](docs/MCP使用说明.html)。
- **三大清晰分类 + 双层隔离**：
  - 翻译词库收敛为 **`角色`**（本尊 + 聚合简称/爱称/外号/组合）、**`机制`**（色珠/技能/原子词与非字面固定机制）、**`专名`**（ALICE 世界观组织/地名/道具/体系）；多义消歧作为独立属性。
  - 提炼产物默认进入「待确认」草稿，经人工审定发布后才进入「已确认」翻译词库约束正文；翻译单元严格区分「待确认 / 有告警 / 已确认」。
  - **并入词库可选「含待审定草稿」**：pending 草稿也可写入 `data/release/` 并标记 `status="pending"`，在词库里集中审核；`Matcher` 只加载 `approved`，因此这些条目**不参与翻译**。草稿获批后再次并入会原地升级为 `approved`，不重复新增。
- **草稿区参与提炼去重**：渲染提炼提示词时，自动把**命中当前切块**的草稿词条（`kind: "staging"`）并入参考词库，同一词在多个文件里出现不会被反复提炼。
- **原文形态优先**：模型提交的规范全角片假名（`ポイズン`）会被还原成原文实际形态（`ﾎﾟｲｽﾞﾝ`）再入库，语境抓取也做 NFKC 归一化比对，避免半角/全角混用导致漏词或语境为空。
- **CrashFever 专项日语切词匹配**：
  - 基于 SudachiPy，修复了片假名原子词边界（如 `ハートパネル`、`プロテクトブレイク`）与游戏自造片假名连写无缝拆分（如 `ボムドロップ`、`ダメパネブレイク`），同时严防单词腰斩误伤。
- **双击即开的统一本地管理台（`启动管理台.bat`）**：
  - 纯 Python 标准库托管，6 大标签页一体管理：**进度管理** / **提炼审定** / **翻译词库** / **翻译对照** / **流程与提示词（交互式 SVG 泳道图 + 双栏联改）** / **同步与状态**，支持词库与原稿手动导入及后台数据自动追加实时刷新。
  - 提炼 / 翻译双队列**左右并排**，各自独立筛选（全部 / 进行中 / 已完成，实时计数）、全选与**批量删除**（两段式确认）。
  - 「命中清单与命中方式」把 ⚖️ 多义与 🎯 翻译备注**归并到对应术语行下方**，不再分散成独立区块。
  - 「📂 打开文件夹」在 Windows 下用 `explorer /select,` 直接**高亮选中**目标报告文件，而非仅打开目录。

---

## 快速开始

### 0. 依赖清单

| 依赖 | 版本 | 用途 | 是否需手动安装 |
| :--- | :--- | :--- | :--- |
| **Python** | 3.12+（实测 3.13.14） | 运行双 MCP 服务与管理台 | 是 |
| **uv** | 近期任意版本 | 虚拟环境与依赖管理（`uv sync`）；MCP 启动不依赖 `uv` | 是 |
| `mcp` | `>=1.0.0` | MCP Python SDK（stdio 服务端），两个服务的运行基础 | 否，`uv sync` 自动装 |
| `sudachipy` + `sudachidict-core` | 随 `uv lock` 锁定 | 日语形态学切词与词典 | 否，自动装 |
| `pytest` | 随开发依赖 | 仅跑测试时需要 | 否，`uv sync --extra dev` |

不需要 API Key、数据库、Node.js、Docker 或任何前端构建；`data/` 与 `input/` 目录首次运行会自动创建。

### 1. 安装

```powershell
git clone https://github.com/Healerart/crashfever_zh.git
cd crashfever_zh
uv sync --extra dev      # 建 .venv 并装齐上述全部依赖（含 pytest）
```

验证安装：

```powershell
uv run python -c "import mcp, sudachipy; print('deps ok')"
uv run pytest -q --basetemp .pytest_tmp   # 应全绿；跑完可删除 .pytest_tmp
```

### 2. 打开本地管理台

双击项目根目录的 `启动管理台.bat`，浏览器会自动打开 `http://127.0.0.1:8765`。

### 3. 在 AI 客户端接入双 MCP

推荐唯一方式：直连 `.venv` 里的解释器。把 `<你的仓库路径>` 换成仓库绝对路径。

启动最快，不经过 `uv` 的环境校验，因此**不会与管理台争抢 `Scripts\*.exe`**：

```json
{
  "mcpServers": {
    "cf-extract": {
      "command": "<你的仓库路径>\\.venv\\Scripts\\python.exe",
      "args": ["-m", "cf_translate.mcp_extract"],
      "cwd": "<你的仓库路径>",
      "env": { "CF_PROJECT_ROOT": "<你的仓库路径>" }
    },
    "cf-translate": {
      "command": "<你的仓库路径>\\.venv\\Scripts\\python.exe",
      "args": ["-m", "cf_translate.mcp_translate"],
      "cwd": "<你的仓库路径>",
      "env": { "CF_PROJECT_ROOT": "<你的仓库路径>" }
    }
  }
}
```

> ⚠️ 不要改用 `uv run cf-extract-mcp` / `uv run cf-translate-mcp` 启动 MCP：`uv run` 每次都会校验/重建环境；管理台 `cf-ui.exe` 正在运行时，会因无法覆盖被占用的 `Scripts\cf-ui.exe` 而报 `os error 5`，客户端显示 `server is disconnected`。

接入后用一句话验证：让 AI「列一下提炼任务 / 翻译任务」，能返回 `{"tasks": [], "count": 0}` 即连通；工具名形如 `mcp__<serverName>__list_extract_tasks`。

### 4. 日常使用流程
1. 原稿（`.json` / `.md` / `.txt`）原样放进 `input/to_extract/`（待提炼）或 `input/to_translate/`（待翻译），也可在管理台网页直接手动上传导入；
2. 让 AI 通过 MCP 初始化获取 `task_id`，按步骤推进提炼或翻译；
3. 提炼任务完成时，原稿会按原相对目录自动复制到 `input/to_translate/`（保留子目录结构；目标已存在则跳过），可直接用于正文翻译；
4. 在管理台实时查看进度、审定发布词库、复核译文并按需导出（`txt` / `md` / `json` / `html`）。

---

## 仓库目录速览

| 目录 / 文件 | 说明 |
| :--- | :--- |
| `rules/` | 4 份 CrashFever 专项提示词与风格规范（术语提炼、风格指南、剧情档案提炼、分组翻译） |
| `data/release/` | 共享翻译词库（`characters.json`、`terms.json`、`manifest.json`），唯一入库的数据目录 |
| `data/staging/` | 待审定术语草稿（含原文语境摘录），**本地流转、不入库** |
| `input/` | 本地只读收件箱（`to_extract/`、`to_translate/`，个人原稿不入库） |
| `src/cf_translate/` | 纯 MCP 核心引擎、双线状态机、切词匹配、确定性 QA 与本地管理台 |
| `docs/架构与使用规范.html` | 完整离线架构与接口规范文档 |
| `docs/MCP使用说明.html` | 两个 MCP 的全部工具、预期输入/输出与状态机契约 |
| `tmp/` | **临时文件夹**：一次性脚本、数据迁移工具与实验代码放这里，已被 `.gitignore` 忽略，不会进入版本库；正式代码请勿放此处 |
| `启动管理台.bat` | Windows 一键启动本地管理台 |
