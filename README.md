# SceneMind Face Tracker 🎯

基于 **YOLO11 + InsightFace** 的实时人脸检测与识别追踪系统。支持摄像头视频流、参考人脸库管理、多设备局域网访问，RTX 4060 GPU 加速。

## 功能特性

- 🔍 **双引擎检测**：YOLO11 检测人体框 + InsightFace (SCRFD+ArcFace) 检测并识别面部
- 🏷️ **身份匹配**：导入参考人脸图片，自动匹配摄像头前的人物身份
- 📷 **实时视频流**：WebSocket 推送 ~30 FPS 的标注帧到浏览器
- 👥 **多人脸支持**：一张图片含多张人脸时自动裁切分别入库
- 🖼️ **缩略图预览**：人脸库显示缩略图，点击可放大查看
- ✏️ **重命名/删除**：人脸库中的参考人脸支持重命名和删除
- 🌐 **局域网访问**：同一网络下手机/平板均可访问
- ⚡ **GPU 加速**：RTX 4060 CUDA 加速 YOLO + onnxruntime-gpu

## 项目结构

```
SceneMind/
├── backend/
│   ├── face_tracker.py   # 核心：YOLO检测 + InsightFace识别 + 跟踪
│   └── app.py            # FastAPI 后端：REST API + WebSocket 视频流
├── frontend/
│   └── index.html        # 前端界面：视频展示 + 人脸库管理
├── environment.yml       # Conda 环境配置
├── run.py                # 启动入口
└── download_models.py    # 模型预下载脚本
```

## 环境要求

- Windows 10/11
- Anaconda / Miniconda
- NVIDIA GPU (可选，CPU 模式也能运行)
- 摄像头设备

## 快速开始

### 1. 创建虚拟环境

```powershell
conda env create -f environment.yml
conda activate scenemind
```

### 2. 预下载模型（首次运行前）

```powershell
python download_models.py
```

这会自动下载：
- `yolo11n.pt` — YOLO11 Nano 人体检测模型 (~5MB)
- `buffalo_l` — InsightFace 人脸检测+识别模型包 (~275MB)

### 3. 启动服务

```powershell
python run.py --port 8765
```

### 4. 打开浏览器

- 本机：http://localhost:8765
- 局域网：终端会显示局域网 IP 地址

## 使用指南

| 操作 | 说明 |
|------|------|
| **开始追踪** | 点击按钮打开摄像头，YOLO 框实时追踪人体，InsightFace 框标注人脸 |
| **导入人脸** | 拖拽或点击上传区域，自动检测并裁切图片中的所有人脸 |
| **重命名** | 点击人脸名称旁的 ✎ 按钮，输入新名称后回车 |
| **放大预览** | 点击人脸缩略图，弹出大图查看 |
| **删除** | 点击 ✕ 按钮移除参考人脸 |

### 框的颜色含义

| 框类型 | 颜色 | 含义 |
|--------|------|------|
| 人体框（粗线） | 🟢 绿色 | 已匹配到参考人脸 |
| 人体框（粗线） | 🟠 橙色 | 未匹配到参考人脸 |
| 人脸框（细线） | 🟢 亮绿 | 已匹配到参考人脸 |
| 人脸框（细线） | 🔵 蓝色 | 未匹配，显示 Face_ID |

## 技术栈

| 组件 | 技术 |
|------|------|
| 人体检测 | YOLO11 Nano (Ultralytics) |
| 人脸检测 | SCRFD (InsightFace buffalo_l) |
| 人脸识别 | ArcFace (InsightFace buffalo_l, 512维) |
| 后端框架 | FastAPI + WebSocket |
| 视频处理 | OpenCV + PIL (中文标签) |
| GPU 加速 | PyTorch CUDA + onnxruntime-gpu |
| 前端 | 原生 HTML/CSS/JS (无框架依赖) |

## 配置参数

可在 `backend/face_tracker.py` 的 `FaceTracker.__init__` 中调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `yolo_model` | `yolo11n.pt` | YOLO 模型（可选 yolo11s/m/l） |
| `detection_size` | `(640, 640)` | 检测分辨率 |
| `match_threshold` | `0.55` | 人脸匹配余弦相似度阈值 |

## 常见问题

**Q: 摄像头打不开？**
A: 检查是否有其他程序占用摄像头。代码会自动尝试 DSHOW → MSMF → DEFAULT 后端。

**Q: 其他设备无法访问？**
A: 以管理员身份运行 `New-NetFirewallRule -DisplayName "SceneMind" -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow`

**Q: 标签显示 ??? 而非中文？**
A: 系统自动使用 Microsoft YaHei / SimHei 字体渲染中文。如字体缺失，回退显示 ASCII。

## License

MIT
