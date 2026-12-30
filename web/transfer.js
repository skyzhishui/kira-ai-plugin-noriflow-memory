/* Storage migration is independent of the general configuration form. */
function memoryTransferCard(ui, settings, currentRevision) {
  const el = ui.el.bind(ui);
  const names = {
    memory_chat_summary: "对话摘要", memory_persona_fact_raw: "原始事实",
    memory_fact_cluster: "事实簇", memory_user_profile: "用户画像",
    memory_entity_alias: "成员别名", memory_entity_edge: "人际关系",
    memory_retain_pending: "待整理对话", _memory_local_kv: "运行记录",
  };
  const line = (text, cls = "muted") => el("p", { class: cls }, [text]);
  const card = el("section", { class: "card transfer-card" });
  const form = el("fieldset", { class: "transfer-form" });
  const output = el("div", { role: "status", "aria-live": "polite" });
  const past = el("details");
  card.append(el("h3", {}, [ui.paw(), "记忆库迁移"]), form, output, past);
  const post = (path, data) => ui.api("/transfer/" + path, { method: "POST", body: JSON.stringify(data) });
  const button = (text, onclick, cls = "btn small ghost") => el("button", { type: "button", class: cls, onclick }, [text]);
  const target = el("input", { autocomplete: "off", spellcheck: "false" });
  const admin = el("input", { type: "password", autocomplete: "off", spellcheck: "false", placeholder: "可选，同一主机及端口的管理员连接串" });
  const create = el("input", { type: "checkbox", checked: "" });
  const change = el("input", { type: "checkbox", checked: "" });
  const preview = el("div");
  const start = button("开始迁移", confirm, "btn small");
  start.disabled = true;
  let pg, plan, running = false, timer;
  let syncPending = false, polling = false;
  function updateBusy() {
    const busy = running || syncPending;
    form.disabled = busy || pg === undefined;
    settings.dispatchEvent(new CustomEvent("transfer-running", { detail: busy }));
  }
  function reset() {
    plan = null;
    start.disabled = true;
    preview.replaceChildren();
  }
  form.addEventListener("input", reset);
  function build(info) {
    if (!info.ready || !["sqlite", "postgres"].includes(info.backend)) {
      pg = undefined;
      reset();
      form.replaceChildren(el("legend", {}, ["记忆服务未就绪"]));
      form.disabled = true;
      output.replaceChildren(line("请先检查源库配置。"));
      return;
    }
    pg = info.backend === "sqlite";
    target.type = pg ? "password" : "text";
    target.placeholder = pg ? (info.saved_dsn ? "留空使用已保存的 PostgreSQL 连接串" : "postgresql://账号:密码@主机:端口/库名") : info.sqlite;
    const direction = pg ? "SQLite → PostgreSQL" : "PostgreSQL → SQLite";
    form.replaceChildren(
      el("legend", {}, [direction]),
      line(pg ? "请准备已安装 pgvector 的服务与 1024 维向量。目标记忆库须为空，确认后将自动建表和创建索引。" :
        "留空沿用 SQLite 路径。已有文件（含空库）会保留为 .bak_时间戳 备份，新库使用原文件名。请先关闭其他连接。"),
      el("label", { class: "transfer-field" }, [pg ? "目标连接串" : "目标文件名", target]),
      ...(pg ? [el("label", { class: "transfer-field" }, ["临时管理员连接串（仅初始化使用，不写入配置）", admin]), el("label", {}, [create, " 缺库时自动创建（需 CREATEDB 权限）"])] : [line("已配置路径 · " + info.sqlite)]),
      el("label", {}, [change, " 验证通过后切换到目标库并保存配置"]),
      line("源库保留。复制期间暂停记忆读写，新对话暂存在内存，结束后补写。请勿重启或卸载插件。"),
      el("div", { class: "transfer-actions" }, [button(pg ? "测试连接" : "检查文件", () => scan(true)), button("扫描记忆库", () => scan(false)), start]),
      preview,
    );
    form.disabled = false;
  }
  async function scan(test) {
    reset();
    output.replaceChildren(line("正在检查目标环境…"));
    form.disabled = true;
    try {
      const data = await post("preview", { source: pg ? "sqlite" : "postgres", admin_dsn: pg ? admin.value.trim() : "", [pg ? "dsn" : "filename"]: pg ? target.value.trim() : target.value, create: create.checked, switch: change.checked, test });
      const dest = data.target;
      const actions = pg ? [dest.create && "创建数据库", dest.enable && "启用 vector 扩展（需相应权限）", "初始化表和索引"].filter(Boolean) :
        [dest.backup ? "保留旧文件备份，原路径安装新库" : "新建文件"];
      output.replaceChildren();
      preview.append(line(`检查通过 · ${dest.name} · ${actions.join("、")}`, ""));
      if (test) return;
      const table = el("table", {}, [el("thead", {}, [el("tr", {}, ["记忆类型", "源库", "目标库"].map(t => el("th", {}, [t])))])]);
      const rows = el("tbody");
      for (const [key, name] of Object.entries(names)) {
        rows.append(el("tr", {}, [name, data.counts[key], dest.counts[key]].map(v => el("td", {}, [String(v)]))));
      }
      table.append(rows);
      preview.append(table, line("预览 5 分钟内有效。所有记录将逐批回读校验。"));
      plan = data;
      start.disabled = false;
    } catch (e) { output.replaceChildren(line(e.message, "transfer-error")); }
    finally { form.disabled = false; }
  }
  function confirm() {
    const current = plan;
    if (!current) return;
    const dest = current.target;
    const note = dest.backup ? "旧文件将重命名为带时间戳的备份。" : dest.create ? "将自动创建目标数据库。" : "";
    ui.confirm("确认迁移记忆库", `将记忆复制至 ${dest.name}。${note}${change.checked ? "校验通过后立即切换并保存存储配置。" : "迁移后继续使用源库。"}请确认目标可信，源库会保留。`, async () => {
      if (current !== plan) return;
      reset();
      form.disabled = true;
      try {
        await post("start", { token: current.token, confirm: true });
        target.value = "";
        admin.value = "";
        running = true;
        updateBusy();
        await poll();
      } catch (e) {
        form.disabled = false;
        output.replaceChildren(line(e.message, "transfer-error"), button("刷新任务状态", poll));
      }
    }, "确认迁移");
  }
  function showJob(job) {
    const elapsed = Math.max(0, Math.floor((job.finished || Date.now()/1000) - job.started));
    output.replaceChildren(line([job.stage, names[job.table], `${job.copied} / ${job.total ?? "…"} 条`, `${elapsed} 秒`].filter(Boolean).join(" · "), ""));
    if (job.running) {
      const bar = el("progress", { "aria-label": "迁移进度" });
      if (job.total) { bar.max = job.total; bar.value = job.copied; }
      output.append(bar);
    } else {
      output.append(line(job.switched ? "已切换并保存配置。" : "继续使用源库。"));
      if (job.error && job.pg_copied) output.append(line("PostgreSQL 已保存校验通过的副本，请核对后再切换。"));
    }
    if (job.backup) output.append(line("备份文件 · " + job.backup));
    for (const text of [job.error, job.warning]) if (text) output.append(line(text, "transfer-error"));
  }
  async function poll() {
    if (polling || !card.isConnected) return;
    clearTimeout(timer);
    polling = true;
    try {
      const info = await ui.api("/transfer");
      if (!card.isConnected) return;
      const job = info.job;
      const finished = running && !job.running;
      running = job.running;
      if (pg === undefined || finished || !info.ready || !info.backend) build(info);
      // Another tab can finish a switch between the initial configuration GET
      // and this card's first poll. Compare snapshots even without a running edge.
      if (!running && job.switched && (!info.revision || info.revision !== currentRevision())) {
        syncPending = true;
      }
      updateBusy();
      if (job.started) showJob(job);
      past.hidden = !info.history.length;
      past.replaceChildren(el("summary", {}, ["本次运行的迁移记录"]), ...info.history.map(j =>
        line(`${new Date(j.started * 1000).toLocaleString()} · ${j.destination} · ${j.stage} · ${j.copied} 条${j.backup ? " · " + j.backup : ""}${j.error ? " · " + j.error : ""}`)));
      // Keep the pending flag until the refreshed snapshot has been applied.
      if (syncPending && !running) {
        const data = await ui.api("/config");
        if (!card.isConnected) return;
        if (!data?.revision || !data.values) throw new Error("配置响应不完整。");
        settings.dispatchEvent(new CustomEvent("storage-changed", { detail: data }));
        syncPending = false;
        updateBusy();
      }
      if (running) timer = setTimeout(poll, 700);
    } catch (e) {
      const message = syncPending ? `存储配置尚未同步，请重试。${e.message}` : e.message;
      output.replaceChildren(line(message, "transfer-error"), button("刷新任务状态", poll));
      if (running) timer = setTimeout(poll, 3000);
    } finally {
      polling = false;
    }
  }
  queueMicrotask(poll);
  return card;
}
