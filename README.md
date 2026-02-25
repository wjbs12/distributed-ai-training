# 分布式AI训练框架

一个专业级的分布式深度学习训练框架，使用 PyTorch 实现模型并行策略，支持多 GPU/多节点的分布式训练。

## 项目特性

- **模型并行** - 将大型模型分割到多个GPU上执行
- **数据并行** - 支持分布式数据采样和梯度同步
- **灵活配置** - 基于 YAML 的配置系统
- **完整测试** - 包括单元测试、集成测试和演示脚本
- **详细日志** - TensorBoard 集成，完整的训练日志记录
- **检查点管理** - 支持模型保存、加载和恢复训练

## 项目结构

```
distributed-ai-training/
├── README.md                      # 项目说明
├── setup.py                       # 包安装配置
├── requirements.txt               # 依赖列表
├── config/
│   └── default_config.yaml        # 默认配置文件
├── src/
│   ├── models/                    # 模型定义
│   │   ├── base_model.py
│   │   ├── resnet.py              # ResNet实现
│   │   └── model_utils.py
│   ├── data/                      # 数据加载
│   │   ├── datasets.py
│   │   └── dataloader.py
│   ├── distributed/               # 分布式训练核心
│   │   ├── model_parallel.py
│   │   ├── communicator.py
│   │   └── synchronizer.py
│   ├── training/                  # 训练框架
│   │   ├── trainer.py
│   │   ├── loss_fn.py
│   │   └── metrics.py
│   ├── utils/                     # 工具函数
│   │   ├── config.py
│   │   ├── logger.py
│   │   ├── checkpoint.py
│   │   └── helpers.py
│   └── inference.py               # 推理模块
├── scripts/
│   ├── train.py                   # 单GPU训练脚本
│   ├── train_distributed.py       # 多GPU分布式训练
│   └── evaluate.py                # 评估脚本
├── tests/                         # 测试套件
│   ├── test_models.py
│   ├── test_dataloader.py
│   ├── test_model_parallel.py
│   ├── test_trainer.py
│   └── test_utils.py
├── logs/                          # 训练日志
├── checkpoints/                   # 模型检查点
└── .gitignore
```

## 安装

### 方式1：使用 pip 安装

```bash
pip install -r requirements.txt
```

### 方式2：从源码安装

```bash
pip install -e .
```

## 快速开始

### 1. 单 GPU 训练

```bash
python scripts/train.py --dataset cifar10 --model resnet18 --epochs 10 --batch-size 32
```

### 2. 多 GPU 分布式训练

```bash
# 使用 torchrun 启动分布式训练
torchrun --nproc_per_node=4 scripts/train_distributed.py \
    --dataset cifar10 \
    --model resnet18 \
    --epochs 10 \
    --batch-size 32
```

### 3. 使用配置文件训练

```bash
python scripts/train.py --config config/default_config.yaml
```

### 4. 评估模型

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

## 支持的模型

- ResNet18
- ResNet34
- ResNet50
- ResNet101

可以通过修改 `--model` 参数选择不同的模型架构。

## 支持的数据集

- CIFAR-10（默认）
- MNIST
- 随机数据集（用于测试）

## 配置说明

编辑 `config/default_config.yaml` 来自定义训练参数：

```yaml
training:
  num_epochs: 10
  batch_size: 32
  learning_rate: 0.001

model:
  name: resnet18
  num_classes: 10

data:
  dataset: cifar10
  augment: true

distributed:
  enabled: false
  world_size: 1
```

## 测试

运行所有测试：

```bash
python -m pytest tests/ -v
```

运行特定测试：

```bash
python -m pytest tests/test_models.py -v
python -m pytest tests/test_trainer.py -v
```

或使用 unittest：

```bash
python -m unittest tests.test_models
python -m unittest tests.test_trainer
```

## 核心模块说明

### 模型 (src/models/)

- **base_model.py** - 所有模型的基类
- **resnet.py** - ResNet实现，支持模型并行
- **model_utils.py** - 模型工厂函数和实用工具

### 数据 (src/data/)

- **datasets.py** - 数据集定义和加载
- **dataloader.py** - 分布式数据加载器

### 分布式训练 (src/distributed/)

- **model_parallel.py** - 模型并行的核心实现
- **communicator.py** - GPU间的通信和同步
- **synchronizer.py** - 梯度同步和同步工具

### 训练 (src/training/)

- **trainer.py** - 主训练循环和验证
- **loss_fn.py** - 损失函数实现
- **metrics.py** - 评估指标（准确率、精确率、召回率等）

### 工具 (src/utils/)

- **config.py** - 配置管理系统
- **logger.py** - 日志和 TensorBoard 集成
- **checkpoint.py** - 检查点保存/加载
- **helpers.py** - 通用辅助函数

## 性能优化建议

1. **批量大小** - 根据 GPU 内存调整，通常 32-128
2. **学习率** - 使用余弦退火调度器
3. **数据增强** - 启用数据增强提升泛化性能
4. **混合精度训练** - 在配置中启用以加快训练速度
5. **梯度累积** - 用于处理超大模型

## 常见问题

**Q: 如何在不同的设备上运行？**

A: 在 `config/default_config.yaml` 中修改 `device` 配置。

**Q: 如何恢复之前的训练？**

A: 检查 `checkpoints/` 目录，使用 `--checkpoint` 参数加载最新的检查点。

**Q: 支持哪些分布式后端？**

A: 目前支持 NCCL（推荐用于多GPU）和 Gloo。

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 作者

AI Training Team

## 致谢

感谢 PyTorch 社区的优秀工具和资源。
