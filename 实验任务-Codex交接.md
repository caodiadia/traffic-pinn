# 实验任务交接（Codex 专用）

> **负责人**：Codex（实验 only，终端跑命令）  
> **交接给 Cursor**：本文件底部 checklist 打勾 + JSON 路径  
> **背景**：Claude Code 不可用；Grid8 r2 已完成（22.98% / 145.9×），Grid10 r2 已完成（21.33% / 319.8×）；T5 加权增训与 HetGAT-lite 静态对照已完成。

---

## 0. 环境与入口

```bash
cd /Users/admin/Desktop/dynamic
source .venv/bin/activate
python -c "import torch; print('ok', torch.__version__)"
```

**Codex 能在 terminal 用吗？** 可以，两种方式：

1. **直接跑 Python**（推荐）：在终端执行下方命令即可，不依赖 Codex CLI。
2. **Codex CLI**：若已安装 OpenAI Codex CLI，可在项目目录对 Codex 说「按 `实验任务-Codex交接.md` 执行」；未安装则 `npm i -g @openai/codex` 或只用方式 1。

项目根目录必须：`/Users/admin/Desktop/dynamic`

---

## 1. 任务优先级（二选一主跑）

| 顺序 | 任务 | 命令 | 完成标准 |
|:---:|------|------|----------|
| **P0** | **Grid 10×10 时变 B1** | 见 §2.1 | ✅ `outputs/grid10_tv_r2/eval_report_tv.json` |
| P1 | Grid8 T5 增训（同网） | 见 §2.2 | ✅ T5 WMAPE 56.69% → 53.53%，但 overall 22.98% → 25.99% |
| P2 | HetGAT-lite 静态对照 | 见 §3.2 | ✅ `outputs/hetgat_lite_static/eval_report.json` |

**不要改**：SF 主结果（5.09% / 85.74×）。论文表 9 现应同时保留 Grid8 r2 与 Grid10 r2。

---

## 2. 命令（复制即用）

### 2.1 Grid 10×10（推荐主跑）

与 Grid8 r2 同协议（150/20/30，200 epoch，λ=0.01）：

```bash
python scripts/run_grid_tv_experiment.py \
  --grid-n 10 --tag-suffix _r2 \
  --n-train 150 --n-val 20 --n-test 30 \
  --epochs 200 --lambda-cons 0.01 --seed 123
```

- 输出：`data/grid10_tv_r2/`、`outputs/grid10_tv_r2/eval_report_tv.json`
- 已完成：WMAPE **21.33%**，加速 **319.8×**，平均节点残差 **16.0 veh**

### 2.2 Grid8 T5 增训（可选，压低高峰尾段误差）

在已有 `grid8_tv_r2` 数据上加长训练：

```bash
python scripts/run_grid_tv_experiment.py \
  --grid-n 8 --tag-suffix _r2_t5 \
  --data-tag-suffix _r2 \
  --skip-data \
  --n-train 150 --n-val 20 --n-test 30 \
  --epochs 300 --lambda-cons 0.01 --seed 123 \
  --period-weights 1,1,1,1,3
```

输出：`outputs/grid8_tv_r2_t5/eval_report_tv.json`

结果：Overall WMAPE **25.99%**；T5 WMAPE **53.53%**；分时段 WMAPE 为 T1=21.74%，T2=46.43%，T3=10.38%，T4=20.76%，T5=53.53%；平均节点残差 **24.45 veh**。

结论：T5 相比 Grid8 r2 的 56.69% 下降 **3.16 pp**，但整体 WMAPE 从 22.98% 升至 25.99%，守恒残差也从 18.0 升至 24.45 veh。论文中应作为“高峰尾段专项补强仍有代价”的局限/消融，不替代 Grid8 r2 主结果。

### 2.3 仅重评（训练已完成）

```bash
python scripts/run_grid_tv_experiment.py --grid-n 10 --tag-suffix _r2 --skip-train --skip-data \
  --n-train 150 --n-val 20 --n-test 30
```

---

## Grid+时变实验汇报（Codex → Cursor）

- 任务: Grid 10×10 时变 B1
- 命令: `python scripts/run_grid_tv_experiment.py --grid-n 10 --tag-suffix _r2 --n-train 150 --n-val 20 --n-test 30 --epochs 200 --lambda-cons 0.01 --seed 123`
- eval_report: outputs/grid10_tv_r2/eval_report_tv.json
- Overall WMAPE: **21.33%**
- 加速 vs 序贯 FW: **319.8×**
- 平均节点残差: **15.98 veh**
- 分时段 WMAPE: T1=17.87%，T2=31.91%，T3=7.80%，T4=16.47%，T5=52.70%
- 问题/备注: T5 仍偏高，但较 Grid8 r2 的 56.69% 有改善；Grid10 支撑“规模增大时 FW 变慢、代理加速比上升”的论述。

## HetGAT-lite 静态对照（Codex → Cursor）

- 任务: HetGAT-inspired static baseline
- 说明: 当前本地环境无 `torch_geometric` / DGL，项目内也无原始 HetGAT 复现代码；因此实现的是依赖少、可复现的 **HetGAT-lite** 静态图注意力对照，不应在论文中写成完整 HetGAT 复现。
- 新增文件: `traffic_assignment/model_hetgat_lite.py`、`scripts/run_hetgat_lite_static.py`
- 命令: `python scripts/run_hetgat_lite_static.py --epochs 250 --lambda-cons 0.01 --out outputs/hetgat_lite_static`
- eval_report: `outputs/hetgat_lite_static/eval_report.json`
- WMAPE: **3.59%**
- MAPE: **3.85%**
- 推断: **1.50 ms/样本**
- 平均节点残差: **6443.67 veh**
- 结论: 静态链路流量精度强，但守恒残差很大，且不含时变反馈；适合作为“图结构静态代理可提高静态精度，但本文贡献在时变反馈与守恒 B1”的旁证或附录对照。

---

## 4. Cursor 接手后

- [x] 若 Grid10 结果好：表 9 加一行或替换叙事
- [x] 更新 `下一步-自主推进清单.md`
- [x] 论文数字与 JSON 核对
- [x] T5 加权增训：写入局限/消融，不替代主结果
- [x] HetGAT-lite 静态对照：写入 Related Work/附录口径，不写成完整复现
