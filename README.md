# Time-Varying UE Traffic Assignment + PINN Surrogate

基于 Frank-Wolfe 的静态/序贯用户均衡（UE）求解器，以及 OD→均衡流量的 PINN 代理模型。当前主线是路线 B：面向时变 OD 的“序贯静态 UE + BPR 跨时段路阻反馈”准动态分配框架，并用时变 PINN 实现多时段快速推断。

## 环境

```bash
cd /Users/admin/Desktop/dynamic
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 快速演示（约 5–15 分钟，适合 smoke test）

```bash
python scripts/run_quick_demo.py
```

## 静态基座流程

```bash
# 1. 生成 Sioux Falls 数据集（FW 标签）
python scripts/setup_sioux_falls.py --n-train 200 --n-val 30 --n-test 50

# 2. 训练 Surrogate
python scripts/train_surrogate.py --epochs 80

# 3. 评估
python scripts/eval_surrogate.py

# 4. Grid 路网 FW 规模实验
python scripts/run_grid_fw.py --sizes 5 8 10 12 15
```

## 时变路线 B 流程

```bash
# 1. 生成时变 OD + 序贯 FW 标签
python scripts/generate_tv_dataset.py --n-train 100 --n-val 20 --n-test 30 --T 5 --K 1

# 2. 训练/评估 B1：OD-only 时变 PINN
python scripts/train_surrogate_tv.py --epochs 150
python scripts/eval_surrogate_tv.py

# 3. 建模必要性：独立 UE vs 序贯反馈 UE
python scripts/run_sequential_benchmark.py --n-scenarios 30 --T 5

# 4. 创新点三：跨时段反馈敏感路段诊断
python scripts/sensitive_link_analysis.py

# 5. P0 补充实验：守恒修正 + B2
python scripts/train_surrogate_tv.py --epochs 150 --lambda-cons 0.01 --out outputs/ablation_tv/full_supply_lam_0.01
python scripts/eval_surrogate_tv.py --model outputs/ablation_tv/full_supply_lam_0.01/best_model_tv.pt --out outputs/ablation_tv/full_supply_lam_0.01
python scripts/plot_conservation_diagnostics.py
python scripts/train_surrogate_tv_b2.py --epochs 120
python scripts/eval_surrogate_tv_b2.py --n-fw-check 5
python scripts/plot_p0_results.py

# 6. 汇报图表
python scripts/plot_advisor_report.py
```

## 当前核心结果

| 实验 | 指标 | 结果 |
|---|---|---:|
| 独立 UE vs 序贯反馈 UE | 平均链路流量偏差 | 38.47% |
| 时变 PINN B1 | WMAPE / 加速比 | 5.09% / 85.74x |
| 时变 PINN B2 | WMAPE / 加速比 | 8.88% / 38.92x |
| B1 守恒修正 | WMAPE / 平均节点残差 | 5.09% / 161.5 veh |
| 敏感路段诊断 | Top 3 敏感路段 | 15->16, 16->15, 15->9 |

## 目录结构

```
traffic_assignment/   # FW、网络、序贯 UE、诊断指标、PINN 模型
scripts/              # 数据生成、训练、评估、消融、图表脚本
data/                 # 下载的网络与 npz 数据集
outputs/              # 模型权重、评估 JSON、图表
静态/                 # 开题文档与实验清单
周报.md               # 可直接交给导师的周报
三条创新点整理.md     # 三条创新点全文（建模 / 求解 / 解释）
论文/                 # 方法章、实验章、导师汇报一页（写作初稿）
创新点-实验图表对应.md # 三条创新点对应的实验、指标和图表
下一步-自主推进清单.md # 当前进度与下一步计划表
```

## 引用数据

Sioux Falls 来自 [TransportationNetworks](https://github.com/bstabler/TransportationNetworks) (TNTP)。
