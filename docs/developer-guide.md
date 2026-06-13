# 鉴伪卫士 — 开发文档 v1.0.0

## 项目概述

鉴伪卫士是一个轻量化深度伪造视频检测系统，面向桌面端部署。采用 MobileNetV2 骨干网络，在 FaceForensics++ C23 上做有监督训练，通过压缩增强提升跨域泛化能力。后端 FastAPI + 前端 React，单端口 8899 同时服务 API 和界面。

### 实验总结

项目在有限的笔记本设备（RTX 4060 Laptop 8GB VRAM）上系统探索了多种泛化策略：

| 技术 | 域内 AUC | 跨域 AUC | 结论 |
|------|----------|----------|------|
| V2 + CE 基线 | 0.9826 | 0.6795 | 基线 |
| V2 + CE + 压缩增强 | 0.9790 | **0.6999** | ★ 唯一有效提升 |
| V2 + ArcFace | 0.9862 | 0.5984 | 损害泛化 |
| V2 + MixStyle | 0.9519 | 0.6009 | 损害泛化 |
| EfficientNet-B2 | 0.9848 | 0.6610 | 过拟合更严重 |

最终方案：**MobileNetV2 + CrossEntropy (label_smoothing=0.1) + 压缩增强**。

## 环境搭建

```bash
# 创建环境
conda create -n cg python=3.13
conda activate cg

# 安装依赖
pip install -r requirements.txt

# 前端依赖（仅开发时需要）
cd frontend && npm install
```

## 项目结构

```
Counterfeit Guard/
├── CounterfeitGuard.py      # 桌面启动器
├── start.bat                # 一键启动脚本
├── configs/                 # YAML 配置文件
│   ├── default.yaml
│   ├── data/datasets.yaml
│   └── training/
│       └── supervised_baseline.yaml
├── src/                     # 核心源码
│   ├── data/                # 数据加载与增强
│   │   ├── dataset.py          # PyTorch Dataset (支持压缩增强)
│   │   ├── augmentations.py    # 数据增强 (JPEG压缩/模糊)
│   │   ├── preprocessing.py    # 人脸检测与预处理
│   │   └── clip_dataset.py     # 视频片段数据集
│   ├── evaluation/
│   │   └── metrics.py          # 评估指标 (AUC/Acc/F1等)
│   ├── explanation/         # 可解释性
│   │   ├── heatmap.py          # Grad-CAM 热力图
│   │   ├── report.py           # HTML 报告生成
│   │   └── temporal_curve.py   # 时序置信度曲线
│   ├── models/
│   │   ├── backbone.py         # DeepfakeDetector (MobileNetV2/V3/B2)
│   │   ├── losses.py           # CE/Focal/ArcFace/LabelSmoothing
│   │   └── temporal.py         # LSTM 时序检测器 (可选)
│   ├── training/
│   │   └── trainer.py          # 训练引擎 (含早停/checkpoint/AMP)
│   └── utils/
│       └── logging.py
├── serving/                 # FastAPI 后端
│   ├── app.py               # 应用入口 (含 CORS/PathTraversal/前端托管)
│   ├── inference.py         # 推理服务 (模型加载 + 人脸检测 + 逐帧推理)
│   ├── routes/
│   │   ├── detect.py        # POST /api/detect
│   │   └── report.py        # GET /api/report/{filename}
│   └── schemas/
├── frontend/                # React + Vite 前端 (全中文)
│   ├── dist/                # 构建产物
│   └── src/
│       ├── api/client.ts    # API 客户端
│       ├── pages/           # UploadPage / ResultPage / HistoryPage
│       ├── components/      # Sidebar / ReportViewer
│       └── App.tsx          # 主应用
├── scripts/                 # 训练/评估/推理脚本
│   ├── train_supervised.py  # 有监督训练入口
│   ├── eval_crossdomain.py  # 跨域评估 (FF++ → Celeb-DF)
│   ├── infer.py             # CLI 推理工具
│   ├── evaluate.py          # 通用评估
│   ├── preprocess_all.py    # FF++ 预处理
│   └── preprocess_celebdf.py # Celeb-DF 预处理
├── tests/                   # 22 项自动化测试
├── checkpoints/
│   └── best.pt              # 最佳模型权重 (2.39M)
├── data/
│   ├── raw/                 # 原始视频
│   │   ├── FaceForensics++_C23/
│   │   └── Celeb-DF_v2/
│   ├── processed/           # 预处理后人脸帧
│   │   ├── real/
│   │   └── fake/
│   └── splits/              # 训练/验证划分
│       ├── train.json
│       └── val.json
└── docs/                    # 文档
```

## 训练流程

### 1. 数据预处理

```bash
# FaceForensics++ C23 人脸提取
python scripts/preprocess_all.py

# Celeb-DF v2 人脸提取（跨域评估用）
python scripts/preprocess_celebdf.py
```

### 2. 有监督训练

```bash
python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml
```

关键配置：
- 模型：MobileNetV2 (ImageNet 预训练)，2.39M 参数
- 输入：224×224，batch=16，grad_accum=2（等效 32）
- 精度：FP16 混合精度
- 优化器：AdamW，lr=1e-4，weight_decay=1e-4
- 调度器：CosineAnnealingLR，T_max=30
- 损失：LabelSmoothingCrossEntropy (smoothing=0.1)
- 增强：压缩增强（仅对 fake 样本施加 JPEG 压缩 + 高斯模糊）
- 早停：patience=8，监控 val_auc

### 3. 跨域评估

```bash
python scripts/eval_crossdomain.py --checkpoint checkpoints/best.pt --backbone mobilenet_v2
```

### 4. 命令行推理

```bash
python scripts/infer.py --input video.mp4 --no-temporal --frames 16
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查，返回模型加载状态 |
| POST | `/api/detect` | 上传视频 (multipart/form-data)，返回检测结果 |
| GET | `/api/report/{filename}` | 查看 HTML 检测报告 |
| GET | `/api/history?limit=50` | 检测历史记录 |

### POST /api/detect 返回示例

```json
{
  "job_id": "abc123def456",
  "filename": "test.mp4",
  "verdict": "FAKE",
  "confidence": 0.97,
  "real_prob": 0.03,
  "fake_prob": 0.97,
  "num_frames": 16,
  "frame_probs": [0.95, 0.98, 0.96, ...],
  "report_path": "D:/.../serving/reports/report_frame_real_20260610_122955.html",
  "processing_time_ms": 935.1
}
```

## 测试

```bash
# 全量测试 (22 项)
python -m pytest tests/ -v

# 单独测服务层
python -m pytest tests/test_serving.py -v
```

测试覆盖：
- 健康检查、OpenAPI schema
- 真实/伪造视频检测
- 不同帧数参数
- 检测确定性（同一视频两次结果一致）
- 报告生成与访问
- 路径遍历防护
- 错误处理（无效格式、空文件、损坏视频、超大文件）
- CORS 安全头
- 检测延迟性能

## 架构决策

1. **单端口架构**：FastAPI 在 8899 端口同时服务 API 和前端静态文件，无需 Node.js 运行时
2. **PathTraversalMiddleware**：在 ASGI 层拦截原始路径中的 `..`
3. **压缩增强仅对 fake 样本**：`do_compress = use_compression && label == 1`，避免实时视频被错误增强
4. **人脸检测集成到服务层**：推理时先 Haar Cascade 检脸 → 裁剪 → 归一到 224×224 → 模型推理
5. **模型选择**：MobileNetV2 (2.39M) 在精度/速度/体积间取得平衡，比 V3-Small (1.0M) 泛化更好，比 EfficientNet-B2 (7.9M) 更不易过拟合
