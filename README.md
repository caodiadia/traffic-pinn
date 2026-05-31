# Static UE Traffic Assignment + PINN Surrogate

基于 Frank–Wolfe 的静态用户均衡（UE）求解器，以及 OD→均衡流量的神经网络代理模型。用于 Sioux Falls benchmark 与 Grid 路网可扩展性实验。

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

## 完整流程（周报正式结果）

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

## 目录结构

```
traffic_assignment/   # FW、网络、数据集、MLP 模型
scripts/              # 数据生成、训练、评估、grid 实验
data/                 # 下载的网络与 npz 数据集
outputs/              # 模型权重、评估 JSON、图表
静态/                 # 开题文档与实验清单
周报.md               # 可直接交给导师的周报
```

## 引用数据

Sioux Falls 来自 [TransportationNetworks](https://github.com/bstabler/TransportationNetworks) (TNTP)。
