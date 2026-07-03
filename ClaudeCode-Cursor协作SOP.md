# Claude Code + Cursor 项目协作 SOP

> 适用项目：`/Users/admin/Desktop/dynamic`  
> 更新：2026-06（Codex 额度用尽，**实验改由 Claude Code 负责**）  
> 核心原则：**Claude Code 跑实验改代码，Cursor 写论文/导出/整合，实验数字定稿后再写入正文。**

---

## 1. 分工（一句话）

| 角色 | 负责 | 不负责 |
|------|------|--------|
| **Claude Code** | 实验、训练、评估、画图（数据图）、脚本修复、JSON 结果 | 大段论文扩写、Word 排版、导师邮件措辞 |
| **Cursor** | 论文 md/Word、§5 讨论、计划表、导师材料、实验完成后的正文落表 | 长时间挂机训练（可协助写脚本，不替代跑完） |

---

## 2. 打开项目后第一句话

### 对 Claude Code 说（实验线）

```text
你在 dynamic 项目，只负责实验线。先读：
- 实验任务-ClaudeCode交接.md
- 论文/Grid时变实验计划.md
然后：git status → 跑 grid5 冒烟 → grid8 主实验 → 把 eval_report_tv.json 路径和数字回报。
不要改 论文/论文初稿.md，除非我明确说可以写 §4.12 草稿。
```

### 对 Cursor 说（写作线）

```text
Claude Code 在跑实验。你负责写作/整合：等 `outputs/grid8_tv_r2/eval_report_tv.json` 出来后，
把表 9 写入论文初稿、更新导师汇报一页、导出 Word。不要改 train/eval 脚本除非 Claude Code 交接说明有 bug。
```

---

## 3. 推荐工作流

```text
Claude Code：跑实验 → 产出 JSON/图 → 交接清单打勾
     ↓
Cursor：核对数字 → 写入 §4.12/表9 → 更新 §5 若需 → 导出 v0.8
     ↓
用户：发给导师 / 决定 commit
```

**不要** Claude Code 和 Cursor 同时改同一脚本或同一论文章节。

---

## 4. Claude Code 实验交付物（每轮必须给）

| 交付物 | 路径 |
|--------|------|
| Grid+时变评估 | `outputs/grid{n}_tv/eval_report_tv.json` |
| 汇总 | `outputs/grid{n}_tv/grid_tv_summary.json` |
| 数据 | `data/grid{n}_tv/{train,val,test}.npz` |
| 模型 | `outputs/grid{n}_tv/best_model_tv.pt` |
| 运行命令 | 写在交接 md 或终端日志 |
| 若失败 | 完整报错 + 停在哪一步 |

**主结果口径（Sioux Falls，勿改）**：B1 WMAPE **5.09%**，加速 **85.74×**，FlowDiff **38.47%**。Grid 结果是**新增一行**，不替换 SF 主结果。

---

## 5. Cursor 在实验后的检查项

实验 JSON 到手后，Cursor 核对：

1. `eval_report_tv.json` 与论文表 9 数字一致  
2. 没有把 9.23% 写成主结果  
3. `下一步-自主推进清单.md` / `导师反馈记录.md` 状态更新  
4. `plot_advisor_report.py` 若需 Grid 对比图再重画  
5. `export_paper_draft_docx.py` 导出含新表  

---

## 6. Git 收口

- **Claude Code**：可 commit `scripts/`、`traffic_assignment/`、小修复；大 outputs 默认不进 git  
- **Cursor**：可 commit `论文/*.md`、导出脚本；与用户确认后再 commit  
- **push**：仅用户明确要求时  

---

## 7. 与旧 Codex SOP 的关系

`Codex-Cursor协作SOP.md` 作废主责分工，仅作历史参考。  
Review 流程仍可沿用：**Claude Code 做完 → Cursor review 数字一致性**（Cursor 可只读 review，也可直接整合进论文，由用户指定）。

---

## 8. 当前最高优先实验（导师 2026-06）

见 **`实验任务-ClaudeCode交接.md`**：Grid+时变 n=5 冒烟 → n=8 主文 → 可选 n=10。
