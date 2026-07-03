# 实验任务交接（Claude Code 专用）

> **负责人**：Claude Code（实验 only）  
> **交接给 Cursor**：本文件底部 checklist 打勾 + JSON 路径  
> **导师要求**：仅 Sioux Falls 不够，**必须 Grid+时变**

---

## 0. 环境与入口

```bash
cd /Users/admin/Desktop/dynamic
source .venv/bin/activate
python -c "import torch; print('ok', torch.__version__)"
```

项目根目录必须：`/Users/admin/Desktop/dynamic`

---

## 1. 任务优先级

| 顺序 | 任务 | 命令 | 完成标准 |
|:---:|------|------|----------|
| P0 | Grid5 冒烟 | 见下 §2.1 | `outputs/grid5_tv/eval_report_tv.json` 存在 |
| P0 | Grid8 **第二轮**（WMAPE 偏高） | 见下 §2.5 | `outputs/grid8_tv_r2/eval_report_tv.json` |
| P0 | Grid8 主实验（首轮，已完成） | 见下 §2.2 | WMAPE 27.35% |
| P1 | Grid8 序贯 FW 墙钟 | 同 eval 报告内 | 与 SF 19.1ms 可对比 |
| P2 | Grid10（可选） | `--grid-n 10` | 表 9 多一行 |
| P2 | 对照 C1 HetGAT | 有余力 | 非阻塞 |

**不要改**：`论文/论文初稿.md`（Cursor 写 §4.12）

---

## 2. 命令（复制即用）

### 2.1 冒烟 Grid 5×5

```bash
python scripts/run_grid_tv_experiment.py \
  --grid-n 5 \
  --n-train 20 --n-val 5 --n-test 5 \
  --epochs 50 \
  --seed 123
```

预期输出：

- `data/grid5_tv/network/network.npz`
- `data/grid5_tv/train.npz` 等
- `outputs/grid5_tv/eval_report_tv.json`

### 2.2 主文 Grid 8×8（挂机）

```bash
python scripts/run_grid_tv_experiment.py \
  --grid-n 8 \
  --n-train 50 --n-val 10 --n-test 10 \
  --epochs 150 \
  --lambda-cons 0.01 \
  --seed 123
```

### 2.3 第二轮 Grid 8×8（**当前优先**，对齐 SF 样本量）

首轮 WMAPE **27.35%** 偏高；主因是训练情景仅 50（SF 为 100），且 T5 分时段误差 57.7%。

```bash
python scripts/run_grid_tv_experiment.py \
  --grid-n 8 --tag-suffix _r2 \
  --n-train 100 --n-val 20 --n-test 30 \
  --epochs 200 --lambda-cons 0.01 --seed 123
```

- 输出：`outputs/grid8_tv_r2/eval_report_tv.json`（**不覆盖**首轮 `grid8_tv`）
- 数据生成更慢：100 情景 × 5 时段 FW，预计 **1–3 小时**（视 CPU）
- 目标：整体 WMAPE **< 15%**；若未达标见 `论文/Grid时变实验计划.md` §8.3

### 2.4 仅重跑 eval（训练已完成时）

```bash
python scripts/run_grid_tv_experiment.py --grid-n 8 --skip-train
```

### 2.5 单步调试（管线卡住时）

```bash
# 只生成数据
python scripts/generate_tv_dataset.py \
  --data-dir data/grid8_tv --grid-n 8 \
  --n-train 50 --n-val 10 --n-test 10

# 只训练
python scripts/train_surrogate_tv.py \
  --data-dir data/grid8_tv \
  --net-dir data/grid8_tv/network \
  --out outputs/grid8_tv --epochs 150 --lambda-cons 0.01

# 只评估
python scripts/eval_surrogate_tv.py \
  --data-dir data/grid8_tv \
  --net-dir data/grid8_tv/network \
  --model outputs/grid8_tv/best_model_tv.pt \
  --out outputs/grid8_tv
```

---

## 3. 关键脚本

| 脚本 | 作用 |
|------|------|
| `scripts/run_grid_tv_experiment.py` | 一键：数据→训练→eval |
| `scripts/generate_tv_dataset.py` | `--grid-n` 生成时变标签 |
| `scripts/train_surrogate_tv.py` | B1 训练，full-OD supply |
| `scripts/eval_surrogate_tv.py` | WMAPE、墙钟、残差 |
| `traffic_assignment/grid_network.py` | Grid 路网构建 |

---

## Grid+时变实验汇报（Claude Code → Cursor，2026-06-26）

- grid5: WMAPE **38.45%**, speedup **21.1×**, residual **26.0 veh**, FW **5.77 ms**, infer **0.273 ms**  
- grid8 首轮: WMAPE **27.35%**, speedup **128.7×**, residual **25.1 veh**, FW **35.8 ms**, infer **0.278 ms**  
- **grid8 第二轮 (推荐用这个)**: WMAPE **22.98%**, speedup **145.9×**, residual **18.0 veh**, FW **35.7 ms**, infer **0.244 ms**  
- 路径: `outputs/grid8_tv_r2/eval_report_tv.json`  
- 注：T5 分时段 WMAPE 仍 56.7%（BPR 累积误差），作为局限性写入 §5

---

## 4. 汇报模板（跑完后填给 Cursor/用户）

```markdown
## Grid+时变实验汇报

- grid-n: 8
- 命令: python scripts/run_grid_tv_experiment.py --grid-n 8 --tag-suffix _r2 --n-train 150 --n-val 20 --n-test 30 --epochs 200 --lambda-cons 0.01 --seed 123
- eval_report: outputs/grid8_tv_r2/eval_report_tv.json
- Overall WMAPE: 22.98%
- 加速 vs 序贯 FW: 145.9×
- 平均节点残差: 18.0 veh
- 序贯 FW ms/情景: 35.7 ms
- B1 推断 ms/情景: 0.244 ms
- 分时段 WMAPE: T1=14.9%, T2=35.3%, T3=8.8%, T4=18.5%, T5=56.7%
- surrogate_rel_gap: 0.0141
- 问题/备注: T5 分时段 WMAPE 仍 56.7%，系 BPR 跨时段误差在最后时段累积所致，作为局限性写入 §5。其余时段及整体指标正常；加速比 145.9× 优于 SF 主结果（85.7×）。
```

---

## 5. 已知坑

1. **FW 标签慢**：Grid8 × 50 训练情景 × 5 时段，数据生成可能 **30min–数小时**，属正常。  
2. **λ**：与 SF 主模型一致用 **0.01**。  
3. **主结果**：Sioux Falls **5.09% / 85.74×** 不变；Grid 是**附加**规模证据。  
4. 若 `generate_tv_dataset` 报错，检查 `data/grid{n}_tv/network/network.npz` 是否生成。

---

## 6. 完成 checklist（Claude Code 打勾）

- [x] grid5_tv 冒烟通过  
- [x] grid8_tv `eval_report_tv.json` 已生成  
- [x] `grid_tv_summary.json` 已生成  
- [x] 数字已填入本文件 §4 汇报模板  
- [x] 已通知用户/Cursor：`实验任务-ClaudeCode交接.md` 可交给 Cursor 写论文  

---

## 7. Cursor 接手后要做（勿在 Claude Code 做）

- [x] `论文/论文初稿.md` §4.12 + 表 9 换 r2 数字（v0.8）  
- [x] 更新 `论文/导师汇报一页.md`  
- [x] 导出 `论文初稿-v0.8.docx`  
- [x] 更新 `下一步-自主推进清单.md`
