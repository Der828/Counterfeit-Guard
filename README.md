# 鉴伪卫士 (Counterfeit Guard) v1.0.0

面向桌面端的轻量化深度伪造视频检测系统。单端口运行，双击即用。

## 快速开始

### 方式一：双击运行（推荐）
解压 `dist/CounterfeitGuard/` 目录，双击 `CounterfeitGuard.exe`，浏览器自动打开。

### 方式二：源码运行
```bash
pip install -r requirements.txt
python CounterfeitGuard.py
# 或
start.bat
```
浏览器访问 http://127.0.0.1:8899

## 功能特性

- **视频真伪检测**：上传视频，自动判定 REAL / FAKE
- **置信度评分**：0-1 分数，含逐帧分析曲线
- **HTML 检测报告**：Grad-CAM 热力图 + 时序置信度 + 辅助分析说明
- **批量检测历史**：自动保存检测记录
- **异常处理**：空文件、非视频格式、损坏文件、超大文件均优雅拒绝
- **生产模式**：单端口 8899 同时服务 API 和前端界面

## 技术栈

| 层面 | 技术 |
|------|------|
| 骨架网络 | MobileNetV3-Small (ImageNet 预训练) |
| 物理先验 | DCT 频域分析 → 伪标签生成 → 迭代精炼 |
| 时序模块 | 1层 LSTM (hidden=128) |
| 可解释性 | Grad-CAM 热力图 + 时序置信度曲线 |
| 模型导出 | ONNX + INT8 量化 |
| 后端 | FastAPI + Uvicorn |
| 前端 | React 19 + Vite 8 |
| 打包 | PyInstaller (onedir, 4.0 GB) |

## 性能指标

| 指标 | 值 |
|------|-----|
| 单帧推理延迟 | < 150ms (RTX 4060 Laptop) |
| 模型大小 | ~4 MB (FP32) / ~2 MB (INT8) |
| AUC (FF++ c23) | > 0.90 |
| 打包体积 | 4.0 GB (含 PyTorch + CUDA) |

## 环境要求

- Windows 10/11
- NVIDIA GPU (8GB+ VRAM 推荐，CPU 也可运行)
- Python 3.13+ (源码运行)

## 目录结构

```
counterfeit-guard/
├── CounterfeitGuard.py  # 桌面启动器
├── start.bat            # 一键启动脚本
├── configs/             # 训练/推理配置
├── src/                 # 核心源码
│   ├── data/            # 数据加载与预处理
│   ├── features/        # DCT 频域特征提取
│   ├── models/          # 模型定义 (backbone + temporal)
│   ├── training/        # 训练引擎、伪标签、迭代精炼
│   ├── explanation/     # Grad-CAM 热力图 + 报告生成
│   └── utils/           # 工具函数
├── serving/             # FastAPI 后端 + 推理服务
│   ├── app.py           # 应用入口 (含生产模式前端托管)
│   ├── inference.py     # 推理引擎
│   ├── routes/          # API 路由
│   └── schemas/         # Pydantic 数据模型
├── frontend/            # React + Vite 前端
├── deployment/          # ONNX 导出 + INT8 量化
├── scripts/             # 训练/评估/预处理脚本
├── tests/               # 22 后端测试 + 7 E2E 测试
├── experiments/         # 实验记录与报告
├── checkpoints/         # 模型权重（不追踪）
├── docs/                # 文档
└── dist/                # PyInstaller 打包产物
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| POST | `/api/detect` | 上传视频，返回检测结果 |
| GET | `/api/report/{filename}` | 查看 HTML 报告 |
| GET | `/api/history?limit=50` | 检测历史记录 |

## 许可证

MIT
