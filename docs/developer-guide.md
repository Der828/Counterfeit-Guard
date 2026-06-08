# 鉴伪卫士 — 开发文档 v1.0.0

## 项目概述

鉴伪卫士是一个轻量化深度伪造视频检测系统，面向桌面端部署。技术路线：有监督 MobileNetV3-Small 基线 → DCT 频域无监督伪标签 → 迭代精炼 → LSTM 时序增强 → 可解释性报告。

## 环境搭建

```bash
# 创建环境
conda create -n cg python=3.13
conda activate cg

# 安装依赖 (使用清华镜像)
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 前端依赖
cd frontend && npm install
```

## 项目结构

```
├── CounterfeitGuard.py    # 桌面启动器 (PyInstaller 入口)
├── CounterfeitGuard.spec   # PyInstaller 打包配置
├── start.bat               # 开发/生产一键启动
├── configs/                # YAML 配置文件
│   ├── training/           # 训练超参配置
│   ├── preprocessing/      # 预处理配置
│   └── serving/            # 推理服务配置
├── src/                    # 核心代码
│   ├── data/               # 数据加载
│   │   ├── preprocessing.py   # 人脸检测+对齐+裁剪 (SCRFD)
│   │   └── clip_dataset.py    # 视频片段数据集
│   ├── features/
│   │   └── dct.py             # 8x8 Block-wise DCT 特征提取
│   ├── models/
│   │   ├── backbone.py        # MobileNetV3-Small 分类器
│   │   └── temporal.py        # LSTM 时序检测器
│   ├── training/
│   │   ├── pseudo_labeler.py      # DCT 聚类伪标签生成
│   │   └── iterative_refiner.py   # 训练→筛选→重训练迭代引擎
│   ├── explanation/
│   │   ├── heatmap.py         # Grad-CAM 热力图
│   │   ├── report.py          # HTML 报告生成
│   │   └── temporal_curve.py  # 时序置信度曲线
│   └── utils/
├── serving/                # FastAPI 后端
│   ├── app.py              # 应用入口 (含 PathTraversalMiddleware + 前端托管)
│   ├── inference.py        # 推理服务 (模型加载、帧提取、检测)
│   ├── routes/
│   │   ├── detect.py       # POST /api/detect (文件上传+检测)
│   │   └── report.py       # GET /api/report/{filename}
│   ├── schemas/
│   │   └── __init__.py     # Pydantic 数据模型
│   ├── reports/            # 生成的 HTML 报告 (运行时)
│   └── uploads/            # 临时上传文件 (运行时)
├── frontend/               # React + Vite 前端
│   └── src/
│       ├── api/client.ts   # API 客户端 (含超时、大小检查)
│       ├── pages/          # UploadPage, HistoryPage 等
│       └── App.tsx         # 主应用 (含错误建议)
├── deployment/             # 模型导出
│   ├── export/to_onnx.py   # PyTorch → ONNX
│   └── quantization/       # INT8 量化
├── scripts/                # 训练/评估入口
│   ├── train_supervised.py
│   ├── train_temporal.py
│   ├── eval_crossdomain.py
│   ├── preprocess_celebdf.py
│   └── infer.py
├── tests/
│   ├── test_serving.py     # 22 项后端测试
│   └── e2e_robustness.py   # 7 项 E2E 健壮性测试
└── experiments/            # 实验记录
```

## 训练流程

### 1. 有监督基线 (阶段一)

```bash
python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml
```
- 模型: MobileNetV3-Small, 224x224, ImageNet 预训练
- 超参: batch=16, FP16, lr=1e-4, epochs=30

### 2. DCT 频域分析 (阶段二)

```bash
python -m src.features.dct --input data/processed/faces --output data/processed/dct_features/
python scripts/analyze_dct.py  # PCA/t-SNE 可视化 + K-Means 聚类
```

### 3. 无监督训练 + 迭代精炼 (阶段二~三)

```bash
python scripts/train_unsupervised.py  # DCT 伪标签训练
python scripts/refine.py --rounds 3    # 迭代精炼 (保留比例 0.6→0.7→0.8)
```

### 4. 时序增强 (阶段三)

```bash
python scripts/train_temporal.py --clip 8 --hidden 128
```

### 5. 跨域评估

```bash
python scripts/eval_crossdomain.py  # FF++ ↔ Celeb-DF 互相测试
```

## API 接口

### POST /api/detect

上传视频文件进行检测。

- **Content-Type**: multipart/form-data
- **参数**: `file` (视频文件), `num_frames` (采样帧数, 默认16)
- **限制**: 500 MB, 仅允许 MP4/AVI/MOV/MKV/WebM/FLV/WMV
- **返回**: `DetectionResponse`

```json
{
  "job_id": "abc123",
  "filename": "test.mp4",
  "verdict": "REAL",
  "confidence": 0.93,
  "real_prob": 0.93,
  "fake_prob": 0.07,
  "num_frames": 8,
  "frame_probs": [0.08, 0.07, ...],
  "report_path": "D:/.../report.html",
  "processing_time_ms": 114.7
}
```

### GET /api/health

```json
{"status": "ok", "service": "Counterfeit Guard API", "version": "1.0.0", "model_loaded": true}
```

## 测试

```bash
# 后端 22 项测试
python -m pytest tests/test_serving.py -v

# E2E 健壮性测试 (需先启动服务)
start.bat
python tests/e2e_robustness.py

# TypeScript + Vite
cd frontend && npx tsc --noEmit && npx vite build
```

## 打包

```bash
pyinstaller CounterfeitGuard.spec --noconfirm
# 输出: dist/CounterfeitGuard/ (4.0 GB)
```

PyInstaller spec 采用 `onedir + COLLECT` 模式，包含：
- 所有 Python 依赖 (PyTorch, torchvision, FastAPI, insightface, etc.)
- 前端构建产物 (frontend/dist/)
- 模型权重 (checkpoints/)
- 配置文件 (configs/)

## 架构决策记录

1. **单端口生产模式**: FastAPI 在 8899 端口同时服务 API 和前端静态文件，无需 Node.js 运行时
2. **PathTraversalMiddleware**: 在 ASGI 层拦截原始路径中的 `..`，补充 Starlette 路径归一化
3. **迭代精炼**: 采用 `训练→筛选→重训练` 三轮迭代，逐步提升伪标签质量
4. **无监督路线**: DCT 频域聚类纯度 > 65% 验证通过后，基于伪标签的无监督训练 AUC 接近有监督水平
5. **模型选择**: MobileNetV3-Small 在精度/速度/体积三者间取得平衡，适合边缘部署
