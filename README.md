<p align="center">
  <img src="web/assets/memory-orb.png" width="132" alt="记忆星图">
</p>

<h1 align="center">NoriFlow · 记忆星图</h1>

<p align="center">面向长期陪伴的 KiraAI 数字生命记忆系统</p>

<p align="center">
  <a href="#记忆管理">记忆管理</a> · <a href="#安装与部署">安装与部署</a> · <a href="#系统架构">系统架构</a> · <a href="#配置参考">配置参考</a> · <a href="CHANGELOG.md">更新日志</a>
</p>

NoriFlow 是 KiraAI 的长期记忆插件。它从日常对话中整理共同经历、个人偏好和约定，让数字生命在长期相处中逐渐了解你。即使一段对话已经离开当前聊天窗口，再次谈起相关话题时，也能参考之前的进展，减少反复交代背景的需要。

## 长期陪伴中的记忆

- **延续话题。** 近期对话可以自动接续。重提更早的经历时，系统会查找相关摘要，并标明当时的时间和参与者。
- **适应交流习惯。** 用户画像分别记录称呼、喜好、交流习惯、近期动态和约定。数字生命可以据此调整语气、回答详略和互动方式。
- **跟进个人变化。** 长期偏好和近期状态分开管理。信息发生变化时，可以更正旧说法。尚未确认、存在矛盾和已经失效的记录都有相应标记。
- **区分群聊成员。** 平台、账号和历史昵称共同帮助识别成员。可选的关系图谱记录成员之间的关系，方便理解多人对话中的指代。

## 记忆管理

在 KiraAI 侧边栏打开 **长期记忆**，进入「记忆星图」。这里可以查看数字生命在回复时会参考哪些内容，也可以直接整理和修正记录。

| 页面 | 可以做什么 |
| --- | --- |
| 总览 | 查看记忆库规模和最近的运行情况。 |
| 用户画像 | 预览某位成员的个人信息、偏好、约定和待定印象。 |
| 事实簇（确信度） | 查看多次对话形成的判断，修正内容或状态。 |
| 原始事实 | 核对从对话中提取的单条记录，查找印象的来源。 |
| 关系图谱 | 浏览成员之间的联系，检查和修正关系状态。 |
| 注入语料 | 按关键词查找、编辑或删除对话摘要。 |
| 设置 | 调整记忆范围、整理频率和检索方式，迁入已有数据。 |

**记忆范围由你决定。** 默认只在当前会话检索对话摘要。若希望私聊能接续其他会话中的近期话题，可以单独开启「跨会话摘要」。这项功能只在私聊中补充当前用户参与过的对话背景，并标注时间和来源渠道。用户画像按人物管理，可在不同会话中使用。

**更正与删除的影响不同。** 更正会保留旧版本，撤回会让一条说法失效。删除摘要只影响相应的记忆记录。若要清理个人数据，请分别检查星图中的用户记忆和 KiraAI 原始聊天记录。

## 安装与部署

适用版本为 **KiraAI 3.0.0rc1 及以上**。个人使用建议选择 SQLite，已有 PostgreSQL 服务的部署也可以使用 pgvector。

### 1. 准备模型

在 KiraAI 的模型设置中配置以下项目。

| 模型设置 | 用途 | 要求 |
| --- | --- | --- |
| 默认快速大语言模型 `default_fast_llm` | 整理对话、提取并合并人物信息 | 用于自动整理记忆 |
| 默认向量嵌入 `default_embedding` | 按语义检索相关经历 | 模型输出维度应与 `embedding_dims` 一致 |
| 默认重排序模型 `default_rerank` | 对候选摘要进一步排序 | 可选，未配置时沿用检索顺序 |

> 记忆存放在你配置的数据库中。使用云端模型时，整理、检索和回复所需的内容可能会发送给相应的模型服务商。

### 2. 安装插件

通过 KiraAI 插件管理安装 [NoriFlow 长期记忆](https://github.com/skyzhishui/kira-ai-plugin-noriflow-memory)，也可以在 KiraAI 根目录手动安装。

```bash
git clone https://github.com/skyzhishui/kira-ai-plugin-noriflow-memory.git data/plugins/kira-ai-plugin-noriflow-memory
```

手动安装时，如果宿主没有自动安装依赖，请在运行 KiraAI 的 Python 环境中执行以下命令。

```bash
python -m pip install -r data/plugins/kira-ai-plugin-noriflow-memory/requirements.txt
```

### 3. 选择存储方式

**SQLite · 个人部署**

保留 `storage_backend=auto` 并将 `dsn` 留空即可。首次启动会在插件数据目录创建 `memory.sqlite3`。如果使用容器部署，请将插件数据目录挂载到持久存储。

**PostgreSQL · 独立数据库部署**

1. 准备已安装 pgvector 的 PostgreSQL 实例，建议为 NoriFlow 单独建库。
2. 在目标数据库中执行 `CREATE EXTENSION IF NOT EXISTS vector;`，并为插件账号授予建表和迁移所需的权限。
3. 在插件配置中将 `storage_backend` 设为 `postgres`，填写 `dsn`。当前表结构使用 `vector(1024)`，向量模型须输出 1024 维，`embedding_dims` 保持 `1024`。

> 切换数据库前请先备份。直接修改存储配置需重新加载插件，已有记忆不会自动搬迁。

**在 SQLite 和 PostgreSQL 之间迁移记忆**

保持源库正常运行，进入 **长期记忆 → 设置 → 记忆库迁移**。检查目标并扫描记忆库，核对数据量和备份提示后再确认。默认会在校验通过后保存配置、切换到新库。取消勾选切换选项即可只复制一份，源库始终保留。

- **迁往 PostgreSQL** 时，请使用已安装 pgvector 的实例和独立空库。自动建库前，插件会用日常账号连接维护库验证登录。建库账号需要 `CREATEDB` 权限和启用 `vector` 扩展的权限。可提供同一实例的临时管理员连接串完成初始化，插件只保存日常连接串。若日常账号不能连接维护库，请先手动建库。目标架构已有其他业务表、记忆或运行数据时会停止迁移。配置和已有向量均须为 1024 维，请沿用原向量模型。
- **迁往 SQLite** 时，默认沿用 `sqlite_path`，未设置时使用插件数据目录下的 `memory.sqlite3`。也可指定同目录下的新文件名，文件名不能包含冒号或控制字符。迁入时会原样保留向量，切换模型不会自动重新生成已有向量。请先关闭其他目标库连接。迁移期间不要由其他程序移动、替换或重建目标文件。插件在同目录校验新副本，再阻止并发写入并完成备份和替换。Windows 上建议使用本地 NTFS 卷。若系统或文件系统不支持安全替换，请改用同目录下未占用的新文件名。若迁移失败且无法自动恢复原库，页面会提示目标仍为新库，请先按备份路径人工恢复。若目标库已被修改，请停止其他写入并重新扫描。目标文件已存在时，即使是空库也会保留 `原文件名.bak_年月日_时分秒` 备份，新库沿用原路径。请预留足够磁盘空间，目录所在文件系统须支持硬链接。
- **复制期间** 可以继续聊天。记忆读写和后台整理暂时停止，新对话在内存中排队，恢复服务前会补写并核对快照。请勿重启或卸载插件。若 PostgreSQL 已完成复制但配置保存失败，请先检查目标副本再切换。
- **切换成功后**，发起迁移的页面会同步存储配置，保留其他未保存的修改。若同一项在其他页面也有修改，请逐项选择使用已保存值或保留本页修改。即使迁移在页面首次查询进度前已经结束，页面也会核对配置版本。同步失败时点击「刷新任务状态」重试。其他已打开的设置页需刷新再保存。

### 4. 启用与迁入

启用插件并让 KiraAI 加载配置。NoriFlow 会自动初始化表结构，就绪后尝试停用内置简单记忆插件 `kira_plugin_simple_memory`。如果两者仍同时启用，请在插件管理中停用后者，避免同一段记忆重复出现。

已有 KiraAI 聊天数据时，可在 **长期记忆 → 设置** 中选择迁入来源。先扫描并核对范围，再执行迁入。插件只读访问源数据，重复迁入会去重。

- **宿主数据库迁入** 读取 KiraAI v3 数据库中的会话摘要。
- **KiraAI 记忆数据迁入** 读取旧版文件保存的对话、事实和别名。迁入的对话会在后台逐步整理。

### 5. 设置主动记忆权限

日常对话的自动整理和回忆无需开放工具权限。若要在聊天中主动查询、写入或更正记忆，请在插件配置中启用对应工具，并将账号加入 **工具白名单用户**。

两个白名单默认都为空，此时所有主动记忆工具均不可用。用户或会话任一命中即可使用已启用的工具。**将群聊加入会话白名单会向全群成员开放工具**，建议优先按账号授权，保持作用域锁定。

<details>
<summary>六个主动记忆工具的用途与编号</summary>

| 工具 | 用途 |
| --- | --- |
| `memory_search` | 查找对话摘要或当前人物事实。指名查询时可附带相关人际关系。 |
| `memory_profile` | 按成员称呼或旧昵称查询画像。 |
| `memory_write` | 记录本人明确要求记住的内容，或用新说法替换原有事实。 |
| `memory_lookup` | 查找本会话已归档的摘要，以及本人待确认、已失效或被替代的说法。 |
| `memory_correct` | 撤回事实、标记存疑或恢复记录。归档摘要只支持恢复。 |
| `memory_remove` | 按普通摘要的文档 ID 删除对应摘要。 |

更正内容前，先用 `memory_search(target="fact")` 核对本人的当前说法，再把 `[簇N]` 中的数字传给 `memory_write` 的 `replaces_cluster_id`。旧版本指向的下一版也可能已经过时。恢复摘要使用 `[id:N]` 中的行号。两个检索工具的 `top_k` 范围为 1–10，默认 5。

</details>

## 系统架构

```mermaid
flowchart TD
    A["KiraAI 对话"] --> B["分批整理对话"]
    B --> C["对话摘要与向量"]
    B --> D["人物事实与可选的关系记录"]
    C --> E[("SQLite 或 PostgreSQL")]
    D --> E
    E <--> F["后台合并事实、更新画像、补算向量"]
    E <--> G["记忆星图与主动记忆工具"]
    H["当前消息与会话范围"] --> I["检索摘要、匹配人物"]
    E --> I
    I --> J["筛选相关内容、去重、标注时间"]
    J --> K["将摘要、画像和相关关系交给 KiraAI 回复"]
```

- **对话结束后**，默认每轮群聊、每 5 轮私聊整理一次。私聊未满 5 轮时，空闲达到 30 分钟后由后台巡检处理。最近的消息可能还没有出现在星图中。
- **后台整理时**，系统合并同一人物的相关事实，结合证据、时间和更正记录更新画像。开启自动归档后，长期未使用的摘要可以退出日常检索，仍可查找和恢复。
- **生成回复前**，系统按会话范围检索相关内容，结合当前人物的画像和可选的关系信息，控制带入本轮对话的记忆数量。

## 配置参考

以下参数按用途分组，默认值来自 [schema.json](schema.json)。初次使用可先保留默认值，按需展开查看。时间单位在说明中标注。

<details>
<summary>基础设置、存储与模型</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enabled` | 布尔 | `true` | 插件总开关。 |
| `storage_backend` | 字符串 | `"auto"` | 可选 auto、sqlite、postgres。auto 按是否配置 dsn 选择数据库。 |
| `dsn` | 敏感文本 | 留空 | PostgreSQL 连接串，包含凭据时请妥善保管。 |
| `sqlite_path` | 字符串 | 留空 | SQLite 文件路径，留空使用插件数据目录下的 memory.sqlite3。 |
| `pool_min` | 整数 | `2` | PostgreSQL 连接池最小连接数。 |
| `pool_max` | 整数 | `8` | PostgreSQL 连接池最大连接数。 |
| `db_command_timeout` | 整数 | `60` | PostgreSQL 单条语句超时秒数，0 表示不限时。 |
| `embedding_model` | 字符串 | 留空 | 指定向量模型，格式为 provider_id:model_id。留空使用宿主默认模型。 |
| `embedding_dims` | 整数 | `1024` | 向量模型输出维度。SQLite 可调整，PostgreSQL 当前固定为 1024。 |

</details>

<details>
<summary>工具权限与会话范围</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enabled_tools` | 多选 | 全部六项 | 选择可用工具，取消全部选择即停用六个工具。 |
| `memory_tools_enabled` | 布尔 | `true` | 额外控制画像、深查、状态调整三个工具。 |
| `allowed_users` | 列表 | `[]` | 允许使用工具的用户，支持账号或 平台:账号。 |
| `allowed_sessions` | 列表 | `[]` | 允许使用工具的会话，支持会话 ID、平台:会话 ID 或完整会话标识。 |
| `tool_scope_locked` | 布尔 | `true` | 将普通检索、写入和删除限定在触发作用域。关闭后显式账号可跨平台检索，删除也不再受触发范围限制。 |
| `summary_recall_session_scoped` | 布尔 | `true` | 将普通摘要检索限定在当前会话，影响自动检索和普通查询工具。 |
| `topic_blacklist` | 列表 | `[]` | 含指定关键词的摘要和画像条目不带入回复。此项不会删除数据。 |
| `cross_session_summary_enabled` | 布尔 | `false` | 在私聊中补充当前用户参与的其他会话近期摘要，独立于普通摘要的会话限制。 |
| `cross_session_summary_top_k` | 整数 | `2` | 跨会话候选摘要数。 |
| `cross_session_summary_max_chars` | 整数 | `1500` | 跨会话摘要总字符数上限，包含引导文字。 |
| `cross_session_summary_max_age_days` | 整数 | `30` | 跨会话摘要最大天数，0 表示不限。 |

</details>

<details>
<summary>对话整理与写入去重</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `retain_interval_group` | 整数 | `1` | 每隔多少轮群聊整理一次。 |
| `retain_interval_private` | 整数 | `5` | 每隔多少轮私聊整理一次。 |
| `flush_idle_s` | 浮点数 | `1800.0` | 会话空闲达到指定秒数后，处理未满一批的对话。 |
| `encode_input_max_chars` | 整数 | `30000` | 单次整理的输入字符上限，0 表示不截断。 |
| `write_dedup_enabled` | 布尔 | `true` | 写入前与本会话的近期摘要比较，避免重复保存。 |
| `write_dedup_window` | 整数 | `8` | 写入去重时检查的近期批次数。 |
| `write_dedup_threshold` | 浮点数 | `0.85` | 达到该相似度时跳过重复摘要，0 表示关闭。 |
| `backfill_interval_seconds` | 浮点数 | `300.0` | 后台补算缺失向量的间隔秒数。 |
| `backfill_batch_size` | 整数 | `64` | 每批补算的记录数。 |

</details>

<details>
<summary>事实合并、画像与时间变化</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `merge_interval_hours` | 浮点数 | `6.0` | 后台合并任务的周期间隔，单位为小时。 |
| `merge_batch_size` | 整数 | `200` | 每批整理的原始事实数。 |
| `candidate_top_k` | 整数 | `20` | 每条事实检索的候选事实簇数量。 |
| `llm_budget_per_cycle` | 整数 | `200` | 每个合并周期用于模型判断的预算。 |
| `score_start_high` | 整数 | `3` | 高置信度事实的初始分数。 |
| `score_start_medium` | 整数 | `2` | 中等置信度事实的初始分数。 |
| `score_cap` | 浮点数 | `10.0` | 单条事实的分数上限。 |
| `promote_threshold` | 浮点数 | `6.0` | 普通事实进入画像的分数门槛。 |
| `demote_threshold` | 浮点数 | `2.0` | 已进入画像的事实降级门槛，应低于进入门槛。 |
| `decay_factor` | 浮点数 | `0.9` | 每次衰减后保留的分数比例。 |
| `decay_interval_days` | 整数 | `14` | 进行一次衰减的间隔天数。 |
| `decay_requires_activity` | 布尔 | `true` | 仅对本周期内活跃的用户执行衰减和降级。 |
| `recent_expire_days` | 整数 | `30` | 近期动态的有效天数。 |
| `recent_promote_threshold` | 浮点数 | `3.0` | 近期动态进入画像的分数门槛。 |
| `commitment_expire_days` | 整数 | `60` | 约定最后一次确认后，经过多少天无新证据转为待定。 |
| `naming_promote_threshold` | 浮点数 | 留空 | 称呼偏好进入画像的门槛，留空沿用 score_start_high。 |
| `naming_prompt_enabled` | 布尔 | `true` | 启用针对称呼偏好的提取规则。 |
| `sticky_evidence_count` | 整数 | `4` | 达到该证据数后保护事实分数，0 表示关闭。 |
| `pending_dead_days` | 整数 | `90` | 待定事实在缺乏新证据时转为失效的天数。 |
| `anchor_profile_size` | 整数 | `5` | 每个画像维度排名靠前、免于自然衰减的条数，0 表示关闭。 |
| `max_persona_profiles` | 整数 | `3` | 群聊每轮最多带入的成员画像数。 |

</details>

<details>
<summary>检索、排序与上下文长度</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `recall_top_k` | 整数 | `5` | 自动检索最多返回的摘要条数。 |
| `recall_relevance_threshold` | 浮点数 | `0.0` | 相关度下限，0 表示不过滤。仅对有可比较分数的结果生效。 |
| `recall_max_tokens` | 整数 | `2048` | 摘要带入上下文的 token 预算，按字符近似估算。 |
| `recall_time_decay_enabled` | 布尔 | `false` | 通过时间衰减优先展示更近的记忆，只调整排序。 |
| `recall_time_decay_half_life_days` | 浮点数 | `90.0` | 时间衰减的半衰期天数，越小越偏向近期。 |
| `recall_expansion_enabled` | 布尔 | `true` | 扩大当前会话内的候选范围。 |
| `recall_expansion_recent_batches` | 整数 | `20` | 扩大候选范围时检查的近期批次数。 |
| `recall_exclude_history_window` | 布尔 | `true` | 排除宿主近期上下文已经包含的内容。 |
| `hybrid_search_enabled` | 布尔 | `true` | 结合向量相似度和 BM25 关键词匹配检索。 |
| `hybrid_rrf_k` | 整数 | `60` | RRF 合并两种检索排名时使用的常数。 |
| `rerank_enabled` | 布尔 | `true` | 启用重排序，需要配置默认重排序模型。 |
| `rerank_candidates` | 整数 | `50` | 重排序候选规模，实际取数也受本轮请求条数影响。 |
| `rerank_sigmoid_enabled` | 布尔 | `false` | 对重排序分数做 sigmoid 变换。模型已输出 0–1 分数时建议保持关闭。 |
| `dedup_similarity_threshold` | 浮点数 | `0.85` | 检索结果的相似度去重阈值，0 表示关闭。 |
| `recent_rollout_enabled` | 布尔 | `true` | 补回刚离开宿主上下文窗口的摘要。 |
| `recent_rollout_batches` | 整数 | `3` | 最多补回的近期批次数。 |
| `recent_rollout_max_chars` | 整数 | `1500` | 补回内容的字符上限。 |
| `recall_time_label_enabled` | 布尔 | `true` | 为检索和补回的记忆标记时间。 |
| `recall_time_label_mode` | 字符串 | `"both"` | relative 为相对时间，absolute 为日期时间，both 同时显示。 |
| `timezone` | 字符串 | 留空 | 留空时优先使用 KiraAI 时区，再使用服务器本地时区。 |

</details>

<details>
<summary>昵称识别与关系图谱</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `recall_hint_enabled` | 布尔 | `true` | 结合当前对话和历史别名识别提及的成员。 |
| `alias_enabled` | 布尔 | `true` | 持久保存并匹配成员使用过的昵称。 |
| `alias_variant_cap` | 整数 | `8` | 每位用户保留的昵称变体数量上限。 |
| `alias_stopwords` | 列表 | `[]` | 不用于成员匹配的常用词列表。 |
| `relation_extract_enabled` | 布尔 | `false` | 从对话中提取人物关系。与回复时引用关系的开关相互独立。 |
| `relation_bot_edge_min_evidence` | 整数 | `2` | 涉及数字生命自身的关系生效所需的最少证据数。 |
| `relation_inject_enabled` | 布尔 | `false` | 话题涉及人物关系时，将相关信息带入回复。 |
| `relation_inject_max_neighbors` | 整数 | `2` | 每位成员最多引用的相邻关系数。 |
| `relation_inject_max_profiles` | 整数 | `2` | 最多补充的相关成员画像数，0 表示只附关系描述。 |
| `relation_inject_max_lines` | 整数 | `3` | 每轮最多附加的关系描述行数。 |
| `relation_label_stopwords` | 列表 | `["朋友", "认识", "熟人", "网友"]` | 忽略过于宽泛的关系词，同时影响记录和引用。 |
| `relation_audit_enabled` | 布尔 | `false` | 定期通过模型检查关系描述和双方身份是否吻合。 |
| `relation_audit_batch_size` | 整数 | `20` | 每批送交模型检查的关系数。 |

</details>

<details>
<summary>摘要归档与恢复</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `summary_lifecycle_enabled` | 布尔 | `false` | 定期归档长期未使用的摘要，保留记录供深查和恢复。 |
| `summary_lifecycle_grace_days` | 整数 | `30` | 摘要写入后至少保留的天数。 |
| `summary_lifecycle_half_life_days` | 浮点数 | `90.0` | 归档半衰期天数。归档时限为最低保留期加三倍半衰期。 |
| `summary_lifecycle_reinforce_window_days` | 整数 | `90` | 在最近这些天内被回忆过的摘要暂不归档。 |
| `summary_lifecycle_interval_days` | 整数 | `7` | 每隔多少天检查一次归档条件。 |
| `summary_lifecycle_reinforce_on_recall` | 布尔 | `true` | 回忆命中后更新使用记录，供归档判断使用。 |

</details>

<details>
<summary>超时、故障恢复与日志</summary>

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `recall_embed_timeout_ms` | 整数 | `2000` | 检索时向量计算的超时毫秒数，超时跳过该次检索。 |
| `recall_rerank_timeout_ms` | 整数 | `3000` | 重排序超时毫秒数，超时沿用原检索顺序。 |
| `recall_network_cooldown_seconds` | 浮点数 | `60.0` | 检索服务异常后的冷却秒数，0 表示关闭。向量与重排序分别计时。 |
| `failure_threshold` | 整数 | `5` | 数据库连续失败达到此次数后暂停访问。 |
| `recovery_seconds` | 浮点数 | `60.0` | 暂停访问后等待多少秒再尝试恢复。 |
| `recall_log_enabled` | 布尔 | `false` | 启用 JSONL 格式的检索评估日志。注意日志访问权限。 |
| `recall_log_path` | 字符串 | 留空 | 留空时写入插件数据目录下的 memory_recall_log.jsonl。 |

</details>

---

NoriFlow 长期记忆 · v1.19.0 · [更新日志](CHANGELOG.md) · [AGPL-3.0](LICENSE)
