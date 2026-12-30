# zync

[![CI](https://github.com/wangxu-account/zync/actions/workflows/ci.yml/badge.svg)](https://github.com/wangxu-account/zync/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | **简体中文**

> **面向 RAG 知识库的“Git 式”增量同步工具。** 只重新 embedding 发生变化的块，并为知识库保留快照、回滚与索引修复能力。

`zync` 位于文档与向量库之间：扫描配置好的文件源，把文档切分成结构化块，与当前活跃快照比较，然后**只把新增或变化的块**发给 embedding 服务。被删除文档的向量会被真正删除；改名或改标题后文本没变的块会复用已有向量；每次同步都会生成一个不可变快照，可查看、可回滚。

它不是又一个 RAG 框架：不负责检索、生成或聊天界面，只补齐现有 RAG 技术栈里最容易被忽略的“同步与版本管理”这一层。

## 为什么选 zync

- **不为没变的文本重复付费。** 改一段话不应该重新 embedding 整本手册。zync 规划到块级别的增删改，文本没变就命中向量缓存。
- **删除是真的删除。** 删文件、重写章节后，旧向量会被清理，不会留在库里污染检索结果。
- **历史可回滚。** 每次同步提交一个快照；`zync log` 查看历史，`zync rollback` 把旧内容恢复为一个新快照。
- **对账与修复。** `zync verify` 检查向量库与账本是否一致；`zync repair` 补缺失向量、删孤儿向量、修正过期的模型指纹。
- **小而本地。** Python 3.11+、SQLite 存状态、嵌入式 LanceDB 存向量；没有常驻服务、没有 Docker、不需要账号；锁文件防止并发写入。

## 快速开始

需要 Python 3.11 或更新版本。

```bash
git clone https://github.com/wangxu-account/zync.git
cd zync
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

也可以直接从 GitHub 安装（尚未发布到 PyPI）：

```bash
pip install "zync-rag @ git+https://github.com/wangxu-account/zync.git"
```

不配置任何 API Key，先用内置的离线 hash embedder 体验（仅用于演示和测试，不具备语义）：

```bash
zync init my-kb --offline
cd my-kb
zync diff      # 预览下一次同步会做什么
zync sync      # 执行并提交第一个快照
zync verify    # 核对向量库与快照
```

或者直接运行自带的 Lumen 示例知识库（在仓库根目录执行）：

```bash
zync -c examples/demo/zync.toml sync
zync -c examples/demo/zync.toml status
```

## 接入真实的 embedding

`zync init` 生成的配置默认使用 OpenAI 兼容的 `/embeddings` 接口。以 [Ollama](https://ollama.com) 为例：

```bash
ollama pull bge-m3
```

```toml
[embedding]
provider = "openai-compatible"
model = "bge-m3"
base_url = "http://localhost:11434/v1"   # 任意 OpenAI 兼容端点
dimensions = 1024                      # 可选；服务商支持时建议显式固定
# api_key_env = "OPENAI_API_KEY"       # 存放密钥的环境变量名；本地免密钥服务无需设置
```

- 使用云端服务时，修改 `base_url` 与 `model`，导出 `api_key_env` 指定的环境变量，然后执行 `zync sync --rebuild`。密钥不会写入 zync.toml 或状态库。
- 只要 embedding 服务商/模型/维度、分块参数或向量库目标发生变化，配置指纹就会改变。此时普通 `zync sync` 会拒绝执行并提示 `--rebuild`，避免把不同模型产生的向量悄悄混进同一个表。
- 输出里的 token 数是确定性**启发式估算**（CJK 字符逐个计、英文单词和标点各计），用于分块、批大小与成本预估，不等于具体模型 tokenizer 的计数。

## 实际运行效果

示例库 `examples/demo` 有 8 篇文档、30 个块。首次同步之后，我们修改 `guides/authentication.md` 的一节、给 `getting-started/quickstart.md` 追加一节，并新增 `guides/monitoring.md`：

```text
$ zync -c examples/demo/zync.toml sync
docs  (0 files, 0 chunks -> 8 files, 30 chunks)
  + docs/getting-started/install.md        new       4 chunks
  + docs/getting-started/quickstart.md     new       4 chunks
  + docs/guides/authentication.md          new       4 chunks
  + docs/guides/deployments.md             new       4 chunks
  + docs/index.md                          new       3 chunks
  + docs/legacy/sso.md                     new       3 chunks
  + docs/operations/runbook.md             new       4 chunks
  + docs/operations/troubleshooting.md     new       4 chunks

Plan (full rebuild)
  embed     30 chunks  (~1,557 tokens)
  reuse     0 chunks  (embedding cache)
  vectors   clear table, upsert 30 rows

Imported: embedded 30 chunks (~1,557 tokens), reused 0, deleted 0.
Snapshot: a2f8635152ae (first snapshot)

# ... 修改 guides/authentication.md、给 getting-started/quickstart.md 追加一节、新增 guides/monitoring.md ...

$ zync -c examples/demo/zync.toml diff
docs  (8 files, 30 chunks -> 9 files, 34 chunks)
  + docs/guides/monitoring.md              new       3 chunks
  ~ docs/getting-started/quickstart.md     modified  5 chunks
  ~ docs/guides/authentication.md          modified  4 chunks

Plan
  embed     5 chunks  (~209 tokens)
  reuse     0 chunks  (embedding cache)
  delete    1 vectors

$ zync -c examples/demo/zync.toml sync
Synced: embedded 5 chunks (~209 tokens), reused 0, deleted 1.
Snapshot: a2f8635152ae -> 846175501212
```

`modified` 行里的 chunks 是该文档当前的块总数；真正要付费的数量看 `embed` / `reuse` / `delete`。快照 ID 与内容和时间有关，你的输出会不同。

## 工作原理

1. **扫描与分块**：Markdown 按标题层级划分 section，代码围栏和表格作为不可拆分的块保留；超长块按 token 窗口切分并带重叠。纯文本也支持。
2. **块指纹**：块 ID 由 `源 + 路径 + 标题路径 + 序号 + 文本哈希` 派生。某节文字变了，只有该节的块换新 ID；文档改名或上级标题变化时 ID 会变，但文本哈希不变，所以向量直接复用缓存，只重写元数据。
3. **规划**：新语料与活跃快照对比，区分需要 embed 的块、可复用缓存的块、只更新元数据的块、要删除的向量。首次同步或配置指纹变化时规划全量重建（清空表后重写，仍尽量复用缓存向量）。
4. **应用**：按块数和估算 token 数分批调用 embedding；每批成功立即写入缓存。之后才动向量库：按块 ID 先删后插（幂等），删除过期向量，最后在一个 SQLite 事务里提交新快照。中途失败时再跑一次 `zync sync` 即可，已缓存的向量不会重复付费。
5. **对账、修复、回滚**：`verify` 对比向量库的 ID 与指纹；`repair` 只补缺失、只删孤儿；`rollback` 从内容库和缓存还原旧快照，并在当前快照之上提交为**新**快照。

更详细的设计和 SQLite 表结构见 [docs/design.md](docs/design.md)。

## 命令

所有命令都支持在命令名前加 `-c/--config PATH`（默认 `zync.toml`）。

| 命令 | 作用 |
| --- | --- |
| `zync init [DIR] [--offline] [--force]` | 生成 `zync.toml` 和示例 `docs/`。`--offline` 使用 hash embedder，`--force` 覆盖已有配置。 |
| `zync diff [--rebuild] [--json]` | 只预览下一次同步，不修改任何东西。 |
| `zync sync [--rebuild] [-m MSG] [--json]` | 增量嵌入、更新向量并提交快照；配置变化后必须加 `--rebuild`。 |
| `zync status` | 显示活跃快照、配置、是否发生配置漂移以及上次运行情况。 |
| `zync log [--json]` | 列出快照（最新在前），`*` 标记当前活跃快照。 |
| `zync rollback SNAPSHOT [-m MSG] [--json]` | 把旧快照内容恢复为新快照；`SNAPSHOT` 可写唯一前缀。 |
| `zync verify [--json]` | 核对向量库与活跃快照/配置；发现漂移时退出码为 1。 |
| `zync repair [--json]` | 修复缺失、孤儿、指纹错误的向量；若配置漂移则拒绝，需用 `sync --rebuild`。 |
| `zync watch [--interval 2.0]` | 轮询源目录，有变化就自动同步。 |

退出码：`0` 成功，`1` 运行时错误或索引漂移，`2` 配置错误，`3` 需要 `--rebuild`。使用 `--json` 时 stdout 只有 JSON，进度信息写入 stderr。

## 配置速查

`zync.toml` 会拒绝未知字段，避免拼写错误悄悄改变行为。相对路径相对于配置文件所在目录解析。

| 配置段 | 字段（默认值） |
| --- | --- |
| `[sources.<id>]` | `type`（`files`）、`path`（必填）、`include`（`["**/*.md", "**/*.txt"]`）、`ignore`（`[]`）。支持 `.md`、`.markdown`、`.txt`；`.git/` 与 `.zync/` 永远忽略。 |
| `[chunking]` | `max_tokens`（`512`，32–8192）、`overlap`（`64`，必须小于 `max_tokens`），单位是启发式 token。 |
| `[embedding]` | `provider`（`openai-compatible` 或 `hash`）、`model`、`base_url`、`api_key_env`（`OPENAI_API_KEY`）、`dimensions`（可选，hash 默认 64）、`batch_size`（`32`）、`max_batch_tokens`（`8192`）、`timeout`（`60.0` 秒）。 |
| `[vector_store]` | `type`（`lancedb`）、`path`（`.zync/vectors`）、`table`（`knowledge`，仅字母、数字、`_`、`-`）。 |
| `[state]` | `path`（`.zync/state.db`）。 |

运行时数据都在 `.zync/` 下（状态库、向量缓存、内容库、向量表、锁文件），不要提交到版本库。API Key 只从环境变量读取，不写入任何文件。

## 基准测试：全量重算 vs zync

```bash
python benchmarks/incremental_vs_full.py
```

脚本把示例知识库复制到临时目录，使用确定性的离线 hash embedder，依次执行 8 次真实编辑（改一节、追加一节、新增文档、改表格一行、删文档、改名、改一节、改 H1 标题），统计两种方式需要送进 embedding 服务的块数。最近一次运行结果：

- 全量重算（含首次导入共 9 步）：**283 块**
- zync：**38 块**，**少 245 块（减少 86.6%）**，共 7 次 provider 调用
- 回滚到初始快照：嵌入 0 块、复用 13 个缓存向量、删除 14 个过期向量，`verify` 通过

完整的分步表格见[英文 README](README.md#benchmark-full-re-embedding-vs-zync)。该基准衡量的是嵌入工作量（成本的主要驱动因素），不是检索质量；节省比例取决于文档变更模式，大改写的收益会低一些。

## 接入检索层

zync 写入你指定的 LanceDB 表，每块一行。向量列名是 `vector`，其余元数据列就是集成契约：`chunk_id`、`vector`、`text_hash`、`token_count`、`source_id`、`path`、`title`、`anchor`（标题路径，如 `Authentication > Rotating a token`）、`ordinal`（同 anchor 下的序号）、`embed_fingerprint`。

```python
import lancedb

db = lancedb.connect(".zync/vectors")
table = db.open_table("knowledge")            # 来自 [vector_store].table
hits = table.search(query_vector).limit(5).to_list()
for hit in hits:
    print(hit["source_id"], hit["path"], hit["anchor"], hit["_distance"])
```

`query_vector` 必须来自与索引行相同的 embedding 模型配置。块原文可用 `hit["text_hash"]` 到 `.zync/state.db` 的 `texts` 表查询（`SELECT text FROM texts WHERE text_hash = ?`）。字段细节见 [docs/metadata-schema.md](docs/metadata-schema.md)。

## v0.1 暂不包含

- **解析**：仅 Markdown 与纯文本；PDF、DOCX、HTML 解析尚未包含。
- **数据源**：仅本地文件；Git、URL、对象存储、SaaS 连接器在路线图中。
- **向量库与模型**：嵌入式 LanceDB + OpenAI 兼容 `/embeddings` 端点（以及离线 hash embedder）；暂无 Chroma、pgvector、Qdrant 适配器。
- **检索能力**：没有 retriever、reranker、prompt 或聊天界面，请用元数据契约对接现有框架或自研代码。
- **配置变化**：修改分块、embedding 或向量库目标后，普通 `sync` 会拒绝执行；不允许回滚到不同配置下建立的快照，需要先恢复对应配置或重建。
- **同步期间的查询**：对同一张表的实时查询可能短暂看到新旧混合的结果。账本只会在向量写入和删除都成功后前移；异常中断后用 `verify` / `repair` 核对修复。
- **其他**：单写者锁文件（进程被强杀后可能需手动删除陈旧锁）；token 数是近似估算；如果通过可变别名使用模型，其输出维度变化不会被自动识别，请固定 `dimensions` 或模型版本。

## 路线图

- v0.2：PDF/DOCX/HTML 解析、Git 仓库与 sitemap 数据源、`watch` 防抖、Chroma 适配器、LangChain/LlamaIndex 接入示例、供 Agent 检查/触发同步的 MCP server。
- v0.3：Notion/飞书/Confluence 连接器、pgvector/Qdrant 适配器、embedding 模型无停机迁移、按来源的权限元数据。
- 始终欢迎：适配器、基准场景和文档改进；较大的改动请先开 issue 讨论。

## 开发

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"      # 或：python -m pip install -e ".[dev]"
pytest -q
ruff check src tests
python benchmarks/incremental_vs_full.py
```

测试覆盖配置校验、Markdown 分块不变量、规划边界情况、增量同步、改名时的缓存复用、配置变化后的重建、失败重试、回滚、对账修复、真实 LanceDB 读写、embedding 接口的本地 HTTP mock 以及 CLI 全流程。CI 在 Ubuntu 与 Windows 上覆盖 Python 3.11–3.13。

开发规范见 [CONTRIBUTING.md](CONTRIBUTING.md)，版本记录见 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。
