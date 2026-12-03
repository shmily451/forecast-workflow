# Forecast Workflow

[English](README.md) | 简体中文

[![CI](https://github.com/shmily451/forecast-workflow/actions/workflows/ci.yml/badge.svg)](https://github.com/shmily451/forecast-workflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

一个既能当作 [Agent Skill](https://agentskills.io/specification) 加载、又能直接运行的时序预测工程。
架构对齐 [Time-Series-Library](https://github.com/thuml/Time-Series-Library)：统一 `run.py` 入口，
`data_provider/` 负责加载，`exp/` 负责训练循环，`models/` 放网络结构，`utils/` 放指标与工具。

与"包装别人的 run.py"不同，训练、评估、对比所需的代码都在本仓库内——demo 在纯 CPU 上不到一分钟
即可跑完，不依赖任何外部数据。

## 解决的问题

实验脚本总在同样五步上反复重写，并且每次都会漂移：窗口长度不一致、划分方式不一致、指标定义不一致。
这里把五步固化成带测试的模块，并把"多模型对比成立"的前置条件写进代码——其中最关键的是
**按航迹（track）划分数据集，而不是按窗口划分**。

## 安装

```bash
# 作为项目级技能
mkdir -p .opencode/skills
git clone https://github.com/shmily451/forecast-workflow.git \
  .opencode/skills/forecast-workflow

# 或当作普通工程直接用
git clone https://github.com/shmily451/forecast-workflow.git
cd forecast-workflow && python run.py --help
```

依赖 Python 3.9+，需要 `numpy`、`pandas`、`torch`。

## 快速开始

```bash
python run.py --task_name long_term_forecast --is_training 1 \
    --model DLinear --data_path data/demo.npz \
    --seq_len 9 --label_len 0 --pred_len 15 \
    --batch_size 64 --learning_rate 1e-3 --train_epochs 30
```

零依赖端到端演示（合成数据 + 两个模型 + CPU）：

```bash
bash examples/run_demo.sh
```

## 结构

```
forecast-workflow/
├── run.py                  # 统一入口
├── data_provider/          # 滑窗构建 + 按轨迹划分 + DataLoader
├── exp/                    # 训练/验证/测试循环，产物落盘
├── models/                 # MODEL_REGISTRY、DLinear、TSMixer
├── utils/                  # 指标、随机种子、EarlyStopping
├── scripts/                # preprocess.py、report.py、compare.sh
├── references/             # metrics.md、troubleshooting.md
├── examples/               # 合成数据 + 一键 demo
└── tests/
```

模型统一实现 `Model(configs)` 与 `forward(x: [B, seq_len, C]) -> [B, pred_len, C]`，
与 Time-Series-Library 的接口一致；新增模型只需在 `models/__init__.py` 注册。

## 公平对比约束

- **按航迹划分，不按窗口划分**：相邻窗口高度重叠，按窗口划分会造成标签泄漏
- **同一轮扫描只变 `--model`**：窗口、batch size、dropout、随机种子保持一致
- **指标在原始量纲上报告**，不使用归一化后的值
- **统一的选模规则**：均按验证集损失、同样的 patience 选 checkpoint

指标定义、窗口级与拼接式协议为何不可比、以及如何用配对 Bootstrap 判断差异是否真实，
见 [references/metrics.md](references/metrics.md)。

## 开发

```bash
python -m pip install numpy pandas torch pytest ruff
python -m pytest tests -q
ruff check .
bash -n scripts/*.sh examples/*.sh && shellcheck scripts/*.sh examples/*.sh
```

## 致谢

模块结构参考 [Time-Series-Library](https://github.com/thuml/Time-Series-Library)（MIT）。
参考模型依据原论文独立实现——DLinear（Zeng et al., AAAI 2023）、TSMixer（Chen et al., TMLR 2023），
未逐行复制上游源码。

## 许可证

[MIT](LICENSE)
