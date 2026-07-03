# Grid + 时变 OD 实验计划（导师必做项）

> **导师意见（2026-06）**：仅 Sioux Falls 不够初稿，**必须补 Grid+时变**。  
> **优先级**：规模实验 + 对照实验 > 英文稿（实验跑时并行写英文）。

---

## 1. 目标

在合成 Grid 路网上复现 Sioux Falls 主流程，证明 B1 在**更大 |A|、更多节点**下仍具有可接受 WMAPE 与相对序贯 FW 的加速比。

| 对比项 | Sioux Falls（已有） | Grid+时变（已补） |
|--------|---------------------|-------------------|
| 路网 | 24 节点，76 链路 | n×n Grid，如 8→64 节点/112 链路 |
| 时变 OD | ✅ | ✅ 同 profile、同 η 扰动 |
| 序贯 FW 教师 | ✅ | ✅ |
| B1 训练/评估 | ✅ 5.09% WMAPE | ✅ Grid8 22.98%，Grid10 21.33% |
| 论文位置 | §4.1–4.6 主结果 | ✅ §4.12 表 9 |

---

## 2. 推荐规模（由小到大）

| 阶段 | grid-n | 节点/链路 | 训练情景 | epoch | 目的 |
|------|--------|-----------|----------|-------|------|
| **冒烟** | 5 | 25/40 | 20/5/5 | 50 | 验证管线 |
| **主文** | **8** | **64/112** | **50/10/10** | **100–150** | 写入论文表 9 |
| **加强** | 10 | 100/180 | 150/20/30 | 200 | 已完成，补强规模外推 |
| 可选 | 15 | 225/420 | 30/10/10 | 80 | 审稿加强（FW 标签慢） |

---

## 3. 一键命令

```bash
cd /Users/admin/Desktop/dynamic && source .venv/bin/activate

# 冒烟（约数分钟–十几分钟，视 CPU）
python scripts/run_grid_tv_experiment.py --grid-n 5 --n-train 20 --n-val 5 --n-test 5 --epochs 50

# 论文主结果（建议过夜或挂机）
python scripts/run_grid_tv_experiment.py --grid-n 8 --n-train 50 --n-val 10 --n-test 10 --epochs 150

# 第二轮：对齐 Sioux Falls 样本量 + 更长训练（推荐）
python scripts/run_grid_tv_experiment.py \
  --grid-n 8 --tag-suffix _r2 \
  --n-train 100 --n-val 20 --n-test 30 \
  --epochs 200 --lambda-cons 0.01

# 若数据已生成，仅重训/重评
python scripts/run_grid_tv_experiment.py --grid-n 8 --tag-suffix _r2 --skip-data \
  --n-train 100 --n-val 20 --n-test 30 --epochs 200
```

**输出路径**：

- 数据：`data/grid{n}_tv/`
- 模型与报告：`outputs/grid{n}_tv/eval_report_tv.json`
- 汇总：`outputs/grid{n}_tv/grid_tv_summary.json`

---

## 4. 论文中要写的表（草案：表 9）

| 路网 | 节点 | 链路 | WMAPE | 加速 vs 序贯FW | 节点残差 |
|------|------|------|------:|---------------:|---------:|
| Sioux Falls | 24 | 76 | 5.09% | 85.74× | 161.5 |
| Grid 8×8 | 64 | 112 | **22.98%** | **145.9×** | **18.0** |
| Grid 10×10 | 100 | 180 | **21.33%** | **319.8×** | **16.0** |

---

## 5. 对照实验（与规模并行）

| 编号 | 对照 | 脚本/说明 | 论文价值 |
|------|------|-----------|----------|
| C1 | HetGAT-lite 同网静态 | 已完成；非完整 HetGAT 复现 | TR-C 对标口径与附录对照 |
| C2 | Sioux Falls **静态** MLP | 已有 §4.9.1 | 时变扩展边际 |
| C3 | B2 vs B1 | 已有表 1 | 机制消融 |

---

## 6. 英文稿并行

实验挂机期间可翻译：**Abstract、§1、§2.5、§3.4、§4.4 表1叙事、§5**（§5 已按 §4 结果重写，便于直译）。

---

## 7. 完成标准（可回复导师）

- [x] `outputs/grid8_tv/eval_report_tv.json` 存在 → **WMAPE 27.35%**（首轮，样本 50/10/10）  
- [x] **第二轮** `outputs/grid8_tv_r2/`：WMAPE **22.98%**（150/20/30，200 epoch；未达 <15% 但较首轮改善 4.4 pp）  
- [x] **Grid10** `outputs/grid10_tv_r2/`：WMAPE **21.33%**，加速 **319.8×**，节点残差 **16.0 veh**  
- [x] **T5 加权增训** `outputs/grid8_tv_r2_t5/`：T5 WMAPE **56.69% → 53.53%**，但 overall WMAPE **22.98% → 25.99%**，作为局限/消融，不替代主结果  
- [x] **HetGAT-lite 静态对照** `outputs/hetgat_lite_static/`：WMAPE **3.59%**、MAPE **3.85%**、节点残差 **6443.7 veh**；仅作 HetGAT-inspired graph baseline，不写成完整复现  
- [x] 论文 §4.12 + 表 9 已换 r2 数字（**v0.9**）  
- [x] 图 1 已更新为含 **MLP 网络逻辑** 的 `fig_framework.png`  
- [x] §5 每节标明对应 §4 表图（v0.6 已做）

---

## 8. 第二轮实验（WMAPE 27.35% 偏高）

### 8.1 首轮诊断

| 现象 | 可能原因 |
|------|----------|
| 整体 WMAPE **27.35%** | 训练情景 **50**（SF 为 **100**），泛化不足 |
| **T5 WMAPE 57.7%** 最差 | 高峰后时段流量模式样本少、误差放大 |
| **T3 仅 13.5%** | 峰值期模式相对好学 |
| val loss ≈ **0.22** @ epoch 150 | 未明显过拟合，可加长训练 |

### 8.2 推荐配置（主跑）

与 Sioux Falls 对齐样本划分，独立输出目录不覆盖首轮：

```bash
cd /Users/admin/Desktop/dynamic && source .venv/bin/activate

python scripts/run_grid_tv_experiment.py \
  --grid-n 8 --tag-suffix _r2 \
  --n-train 100 --n-val 20 --n-test 30 \
  --epochs 200 --lambda-cons 0.01
```

输出：`data/grid8_tv_r2/`、`outputs/grid8_tv_r2/eval_report_tv.json`

### 8.3 若仍 > 15%：消融顺序

1. `--epochs 300`（同数据）
2. `--lambda-cons 0.005` 或 `0.02`（各跑一版，`--tag-suffix _r2_l005`）
3. Grid **10×10** 同协议：`--grid-n 10 --tag-suffix _r2`
4. 检查 `wmape_by_period_pct`：若仅 T5 差，可在 §4.12 分时段讨论

### 8.4 论文更新（已完成）

| 结果 | 动作 |
|------|------|
| WMAPE 22.98%（Grid8 r2）+ 21.33%（Grid10 r2） | 表 9 同时保留 Grid8 与 Grid10；T5 仍偏高（Grid10 为 52.7%），已写入 `论文/论文初稿.md`；下一步导出新版 Word |
| T5 加权增训 | T5 降至 53.53%，但整体 WMAPE 升至 25.99%；结论写为“尾段专项补强存在精度—守恒代价” |
| HetGAT-lite 静态对照 | 静态 WMAPE 3.59%，但守恒残差大且不含时变反馈；结论写为“图结构静态代理有效，本文贡献在时变反馈与守恒约束” |
