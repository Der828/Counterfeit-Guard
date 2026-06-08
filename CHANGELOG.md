# Changelog

## v1.0.0 (2026-06-08)

### 新增
- 完整的桌面端深度伪造视频检测系统
- MobileNetV3-Small 单帧分类器 + LSTM 时序模块
- DCT 频域先验驱动的无监督伪标签生成与迭代精炼
- Grad-CAM 热力图 + 时序置信度曲线 + HTML 检测报告
- FastAPI 后端 (port 8899) + React 前端，生产模式单端口运行
- PyInstaller 打包为 Windows 可执行文件 (4.0 GB)
- 22 项后端单元测试 + 7 项 E2E 健壮性测试

### 支持的数据集
- FaceForensics++ (c23)
- Celeb-DF v2
- 支持自定义视频输入

### 安全特性
- PathTraversalMiddleware 中间件
- 文件大小限制 (500 MB)
- 格式白名单校验
- 损坏视频检测
- 空文件拒绝
- 错误分类处理 (400 / 413 / 503)

### 已知限制
- 仅支持单 GPU 推理
- 长视频 (>5分钟) 检测时间较长
- 打包体积较大 (4 GB，含完整 PyTorch 运行时)
- 未适配 macOS / Linux
