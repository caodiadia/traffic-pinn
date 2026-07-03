# Codex + Cursor 项目协作 SOP

> **当前**：实验主责 **Codex**（见 `实验任务-Codex交接.md`）；写作 **Cursor**。  
> Claude Code 交接文件 `实验任务-ClaudeCode交接.md` 保留作历史参考。

> 适用项目：`/Users/admin/Desktop/dynamic`  
> 核心原则：**Codex 负责主线推进，Cursor 负责 review 查漏，Git 由 Codex 最后统一收口。**

---

## 1. 打开项目后的第一句话

每次重新打开项目，先对 Codex 说：

```text
先同步项目状态，检查 git、计划表、当前主结果和下一步任务。
```

Codex 负责检查：

- `git status`
- 最近修改文件
- `下一步-自主推进清单.md`
- 当前主结果 JSON
- 论文/汇报材料是否与实验结果一致
- 今天最该推进的任务

---

## 2. Codex 负责 Work

主线工作交给 Codex：

- 跑实验
- 改代码
- 写论文初稿/英文稿
- 更新计划表
- 更新 README/周报/路线文档
- 导出 Word/PDF
- 统一数字、图表、脚本路径
- 判断 Cursor review 里的建议是否该采纳

注意：**不要同时让 Cursor 改同一批文件**，否则容易互相覆盖、口径打架。

---

## 3. Cursor 负责 Review Only

Codex 完成一轮 work 后，再让 Cursor 检查。给 Cursor 的固定提示词：

```text
不要修改文件，只做 review。请检查：
1. 文档、脚本、outputs 的数字是否一致；
2. 是否还有旧 WMAPE、旧图、旧路径；
3. README/计划表/论文初稿是否引用了过期结果；
4. git status 里还有哪些未提交文件；
5. 哪些结果因为 .gitignore 不会进 GitHub。
最后只列问题和建议，不要改代码。
```

Cursor 的角色是：

- 查旧数字
- 查旧路径
- 查旧图
- 查脚本默认目录
- 查文档和磁盘结果是否不一致
- 查 Git 有没有没收尾

Cursor 不负责最终决策，也不直接改文件。

---

## 4. 把 Cursor Review 发回 Codex

Cursor 给出 review 后，把截图或文字发给 Codex，并说：

```text
Cursor review 结果如下，你判断哪些要采纳并收尾。
```

Codex 负责：

- 验证 Cursor 的问题是否真实存在
- 采纳正确项
- 拒绝不必要或有风险的项
- 修代码、脚本、文档、图表、导出文件
- 重新跑测试
- 做一致性扫描

不要直接按 Cursor 的命令执行。比如“复制模型到默认目录”通常只是半步，还需要同步图表脚本、导出脚本和文档引用。

---

## 5. Git 最后由 Codex 收口

当一轮任务完成后，对 Codex 说：

```text
这一轮可以收尾，帮我整理 git，告诉我哪些该 commit，哪些 outputs 不进 git。
```

Codex 负责：

- 列出变更文件
- 区分代码、论文、导出文件、outputs
- 判断哪些文件应该进 Git
- 判断哪些文件被 `.gitignore` 排除
- 建议 commit message
- 经用户确认后再 `git add` / `git commit` / `git push`

注意：`outputs/` 默认在 `.gitignore` 里，实验图和 JSON 通常不会自动进 GitHub。若需要给别人复现或换机器查看，应单独打包关键 outputs，或明确决定是否强制加入少量结果文件。

---

## 6. 每轮结束要导出的导师材料

每次完成一轮重要工作后，对 Codex 说：

```text
这一轮结束，帮我更新并导出给导师的材料。
```

Codex 需要检查并更新：

- `论文/导师汇报一页.md`
- `论文/导出/导师汇报一页纸-路线B.docx`
- `论文/导出/导师汇报一页纸-路线B.pdf`
- `论文/导出/导师汇报一页纸-路线B-文字版.pdf`
- `论文/论文初稿.md`（如果本轮涉及论文主稿）
- `下一步-自主推进清单.md`
- `周报.md`（如果本轮有重要实验或导师沟通）

如果本轮更新了实验结果，还要重画或确认这些图：

- `outputs/advisor_report/fig_sequential_benchmark.png`
- `outputs/advisor_report/fig_tv_surrogate.png`
- `outputs/sensitive_links/sensitive_links.png`
- `outputs/conservation_diagnostics/conservation_summary.png`
- `outputs/p0_summary/p0_summary.png`（仅作 B1/B2 归档对照）

发给导师的最小包建议：

| 材料 | 路径 | 用途 |
|---|---|---|
| 一页汇报 PDF | `论文/导出/导师汇报一页纸-路线B.pdf` | 微信/邮件快速查看 |
| 一页汇报 Word | `论文/导出/导师汇报一页纸-路线B.docx` | 导师可编辑批注 |
| 文字版 PDF | `论文/导出/导师汇报一页纸-路线B-文字版.pdf` | 微信里更稳、更轻 |
| 论文初稿 | `论文/论文初稿.md` | 需要导师看论文结构时发送 |
| 主结果图 | `outputs/advisor_report/fig_tv_surrogate.png` | B1 精度与速度 |
| 建模对照图 | `outputs/advisor_report/fig_sequential_benchmark.png` | 说明跨时段反馈必要性 |
| 敏感路段图 | `outputs/sensitive_links/sensitive_links.png` | 支撑创新点三 |
| 守恒修正图 | `outputs/conservation_diagnostics/conservation_summary.png` | 说明 full-OD supply 修正 |

发送前 Codex 必须做一次一致性检查：

```text
检查 PDF/Word/Markdown/图表/JSON 是否都使用当前主结果：
B1 = full-OD supply + λ=0.01，WMAPE 5.09%，加速 85.74×。
旧 B1 = 9.23% 只能作为历史基准或对照，不能写成当前主结果。
```

---

## 推荐工作流

```text
Codex work
→ Cursor review only
→ Codex verify & fix
→ Codex test
→ Codex export advisor package
→ Codex git
```

---

## 分工一句话

**Codex 当主笔和工程负责人，Cursor 当审稿人和查漏工具，Git 由 Codex 最后统一收口。**
