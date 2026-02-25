# 分布式 AI 训练框架 - 使用指南

## 项目完成概览

已成功创建一个完整的分布式深度学习训练框架。项目包含：

- **33 个 Python 源文件**
- **完整的项目结构**
- **2 个 Git 提交**
- **417 KB 项目大小**

## 快速开始

### 第 1 步：安装依赖

```bash
cd D:\HuaweiMoveData\Users\13764\Desktop\my\distributed-ai-training
pip install -r requirements.txt
```

### 第 2 步：验证项目结构

```bash
python demo.py
```

### 第 3 步：运行演示训练（使用随机数据）

```bash
python scripts/train.py --dataset dummy --model resnet18 --epochs 2 --batch-size 32
```

### 第 4 步：使用实际数据集训练

```bash
# 使用 CIFAR-10
python scripts/train.py --dataset cifar10 --model resnet18 --epochs 10 --batch-size 32 --lr 0.001
```

### 第 5 步：多 GPU 分布式训练

```bash
# 在有多个 GPU 的机器上运行
torchrun --nproc_per_node=4 scripts/train_distributed.py --dataset cifar10 --epochs 10
```

### 第 6 步：评估模型

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

## 项目结构详解

### 核心模块

| 模块 | 功能 |
|------|------|
| `src/models/` | 模型定义（ResNet 等） |
| `src/data/` | 数据加载和预处理 |
| `src/distributed/` | 分布式训练核心 |
| `src/training/` | 训练循环和度量 |
| `src/utils/` | 工具函数和配置 |

### 训练脚本

| 脚本 | 用途 |
|------|------|
| `scripts/train.py` | 单 GPU 训练 |
| `scripts/train_distributed.py` | 多 GPU 分布式训练 |
| `scripts/evaluate.py` | 模型评估 |

### 测试

| 测试文件 | 覆盖内容 |
|---------|---------|
| `tests/test_models.py` | 模型功能测试 |
| `tests/test_dataloader.py` | 数据加载器测试 |
| `tests/test_model_parallel.py` | 并行训练测试 |
| `tests/test_trainer.py` | 训练器功能测试 |
| `tests/test_utils.py` | 工具函数测试 |

## 支持的功能

### 模型架构
- ✅ ResNet18, 34, 50, 101
- ✅ 自定义模型支持
- ✅ 模型工厂函数

### 数据集
- ✅ CIFAR-10
- ✅ MNIST
- ✅ 自定义数据集支持
- ✅ 虚拟数据集（用于测试）

### 分布式训练
- ✅ 多 GPU 数据并行（DDP）
- ✅ 模型并行基础
- ✅ 梯度同步
- ✅ 分布式采样

### 功能特性
- ✅ TensorBoard 日志记录
- ✅ 检查点保存/恢复
- ✅ 配置管理
- ✅ 自适应学习率调度
- ✅ 多种损失函数
- ✅ 性能度量（精确率、召回率等）

## 配置示例

### 使用 YAML 配置文件

编辑 `config/default_config.yaml`：

```yaml
training:
  num_epochs: 100
  batch_size: 64
  learning_rate: 0.01

model:
  name: resnet50
  num_classes: 10

distributed:
  enabled: true
  world_size: 4
  backend: nccl
```

## 常用命令

```bash
# 查看可用模型
python -c "from src.models.model_utils import get_model_names; print(get_model_names())"

# 运行单元测试
python -m pytest tests/ -v

# 运行特定测试
python -m pytest tests/test_models.py -v

# 查看项目统计
cloc .
```

## 性能优化建议

1. **批量大小** - 根据 GPU 内存调整（建议 32-256）
2. **学习率** - 使用学习率预热和衰减
3. **数据增强** - 启用以提高泛化性能
4. **混合精度** - 在配置中启用以加快训练
5. **梯度累积** - 用于处理大批量梯度计算

## 文件清单

### 源代码（src/）
- `__init__.py` - 包初始化
- `inference.py` - 推理模块

#### 模型 (models/)
- `base_model.py` - 基础模型类
- `resnet.py` - ResNet 实现
- `model_utils.py` - 模型工厂和工具
- `__init__.py`

#### 数据 (data/)
- `datasets.py` - 数据集定义
- `dataloader.py` - 数据加载器
- `__init__.py`

#### 分布式 (distributed/)
- `model_parallel.py` - 模型并行
- `communicator.py` - 分布式通信
- `synchronizer.py` - 同步工具
- `__init__.py`

#### 训练 (training/)
- `trainer.py` - 主训练循环
- `loss_fn.py` - 损失函数
- `metrics.py` - 评估指标
- `__init__.py`

#### 工具 (utils/)
- `config.py` - 配置管理
- `logger.py` - 日志记录
- `checkpoint.py` - 检查点管理
- `helpers.py` - 辅助函数
- `__init__.py`

### 脚本 (scripts/)
- `train.py` - 单 GPU 训练
- `train_distributed.py` - 分布式训练
- `evaluate.py` - 评估脚本

### 测试 (tests/)
- `test_models.py` - 模型测试
- `test_dataloader.py` - 数据加载测试
- `test_model_parallel.py` - 并行测试
- `test_trainer.py` - 训练器测试
- `test_utils.py` - 工具测试
- `__init__.py`

### 配置和文档
- `config/default_config.yaml` - 默认配置
- `README.md` - 项目说明
- `requirements.txt` - 依赖列表
- `setup.py` - 包设置
- `.gitignore` - Git 忽略
- `demo.py` - 演示脚本
- `QUICKSTART.md` - 本文件

## Git 仓库信息

```
项目位置: D:\HuaweiMoveData\Users\13764\Desktop\my\distributed-ai-training
仓库大小: 417 KB
文件总数: 46
Python 文件: 33
提交数: 2
```

## 后续开发建议

1. **集成更多模型** - Vision Transformer, EfficientNet 等
2. **支持更多数据集** - ImageNet, COCO 等
3. **添加高级优化** - 混合精度训练、知识蒸馏
4. **性能分析** - Profiling 和优化
5. **云部分署** - Docker 容器化

## 故障排除

### PyTorch 导入错误
```bash
# 安装 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### CUDA 不可用
```bash
# 使用 CPU 训练（较慢）
export CUDA_VISIBLE_DEVICES=""
python scripts/train.py --dataset dummy
```

### 内存不足
```bash
# 减小批量大小
python scripts/train.py --batch-size 16
```

## 许可证

MIT License

## 联系方式

如有问题，请参考 README.md 或创建 Issue。

---

祝您训练愉快！
