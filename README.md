# 鉴伪卫士 (Counterfeit Guard)

面向边缘场景的轻量化、无监督深度伪造视频检测系统。

## 技术栈

- **骨架网络**: MobileNetV3-Small (ImageNet 预训练)
- **物理先验**: DCT 频域分析 → 伪标签生成 → 迭代精炼
- **推理框架**: ONNX Runtime / TFLite
- **后端**: FastAPI + Uvicorn
- **前端**: Tauri + React（桌面端 GUI，待构建）

## 环境要求

- Python 3.13+
- PyTorch 2.6+ (CUDA 12.4)
- 8GB+ VRAM GPU（训练）

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 有监督基线训练
python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml

# 无监督训练（DCT 伪标签）
python scripts/train_unsupervised.py --config configs/training/unsupervised.yaml

# 评估
python scripts/evaluate.py --checkpoint checkpoints/model.pt --dataset FF++

# 推理单视频
python scripts/infer.py --input video.mp4 --output report/
```

## 目录结构

```
counterfeit-guard/
├── configs/           # 所有配置文件
├── data/              # 数据集与预处理产物（不追踪）
├── src/               # 核心源码
│   ├── data/          # 数据加载与预处理
│   ├── features/      # 物理先验特征提取 (DCT)
│   ├── models/        # 模型定义
│   ├── training/      # 训练引擎与迭代精炼
│   ├── evaluation/    # 评估指标与跨域测试
│   ├── explanation/   # 可解释性（热力图 + 报告）
│   └── utils/         # 工具函数
├── deployment/        # 模型导出与量化
├── serving/           # FastAPI 后端
├── frontend/          # 桌面 GUI
├── tests/             # 单元与集成测试
├── experiments/       # 实验记录
├── docs/              # 文档
└── scripts/           # 入口脚本
```

## 许可证

待定
