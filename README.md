# 鉴伪卫士 (Counterfeit Guard) v1.0.0

面向桌面端的轻量化深度伪造视频检测系统。单端口运行，双击即用。

## 快速开始

### 源码运行
```bash
pip install -r requirements.txt
python CounterfeitGuard.py
:: 或双击
start.bat
```
浏览器自动打开 http://127.0.0.1:8899 ，上传视频即可检测。

## 功能特性

- **视频真伪检测**：上传视频 → 自动抽取 16 帧 → 人脸检测 → 逐帧推理 → 聚合判定 REAL / FAKE
- **置信度评分**：0-1 概率值，含逐帧分析曲线
- **HTML 检测报告**：Grad-CAM 热力图 + 帧级置信度 + 辅助分析
- **检测历史**：自动保存最近 100 条记录
- **异常处理**：空文件、非视频格式、损坏文件、超大文件均优雅拒绝
- **单端口架构**：8899 端口同时服务 API 和前端界面

## 技术栈

| 层面 | 技术 |
|------|------|
| 骨干网络 | MobileNetV2 (2.39M 参数, ImageNet 预训练) |
| 训练策略 | CrossEntropy + Label Smoothing + 压缩增强 |
| 可解释性 | Grad-CAM 热力图 |
| 后端 | FastAPI + Uvicorn |
| 前端 | React 19 + Vite + TypeScript |
| 人脸检测 | Haar Cascade (OpenCV) |

## 性能指标

| 指标 | 值 |
|------|-----|
| 模型参数 | 2.39M |
| 单帧推理 | < 10ms (RTX 4060 Laptop) |
| 视频检测延迟 | ~1s（16 帧, 含人脸检测） |
| FF++ C23 AUC | 0.9790（域内） |
| Celeb-DF v2 AUC | 0.6999（跨域泛化） |

## 环境要求

- Windows 10/11
- NVIDIA GPU (8GB+ VRAM 推荐) 或 CPU
- Python 3.13+
- FFmpeg（视频解码用，需在 PATH 中）

## 目录结构

```
Counterfeit Guard/
├── CounterfeitGuard.py    # 桌面启动器
├── start.bat              # 一键启动
├── configs/               # 训练/数据配置
│   └── training/
│       └── supervised_baseline.yaml
├── src/                   # 核心源码
│   ├── data/              # 数据加载、增强、预处理
│   ├── evaluation/        # 评估指标
│   ├── explanation/       # Grad-CAM + 报告生成
│   ├── features/          # 特征提取
│   ├── models/            # 模型定义 (MobileNetV2 backbone)
│   ├── training/          # 训练引擎
│   └── utils/             # 工具函数
├── serving/               # FastAPI 后端
│   ├── app.py             # 应用入口 (含前端托管)
│   ├── inference.py       # 推理服务 (含人脸检测)
│   └── routes/            # API 路由
├── frontend/              # React 前端
│   └── dist/              # 构建产物
├── scripts/               # 训练/评估/推理脚本
│   ├── train_supervised.py
│   ├── eval_crossdomain.py
│   ├── infer.py
│   ├── preprocess_all.py
│   └── preprocess_celebdf.py
├── tests/                 # 22 后端测试
├── checkpoints/           # 模型权重
│   └── best.pt
└── docs/                  # 文档
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查，返回模型加载状态 |
| POST | `/api/detect` | 上传视频 (multipart/form-data)，返回检测结果 |
| GET | `/api/report/{filename}` | 查看 HTML 检测报告 |
| GET | `/api/history?limit=50` | 检测历史记录 |

## 训练

```bash
# FF++ 预处理
python scripts/preprocess_all.py

# 训练
python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml

# Celeb-DF 跨域评估
python scripts/preprocess_celebdf.py
python scripts/eval_crossdomain.py --checkpoint checkpoints/best.pt --backbone mobilenet_v2
```

## 许可证

MIT
