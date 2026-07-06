"""
FastAPI 后端 —— 提供摄像头视频流 + 人脸追踪 + 参考图管理
"""
import asyncio
import base64
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from face_tracker import FaceTracker
from dahua_camera import DahuaCameraManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CameraManager")

# ---------- 全局初始化 ----------
app = FastAPI(title="SceneMind Face Tracker")

# 静态文件 & 前端
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# 初始化追踪器（首次使用时会自动下载 YOLO 和 InsightFace 模型）
tracker: FaceTracker | None = None


def get_tracker() -> FaceTracker:
    global tracker
    if tracker is None:
        tracker = FaceTracker(
            yolo_model="yolo11n.pt",       # YOLO11 Nano, 自动下载, 检测 person
            detection_size=(640, 640),
            match_threshold=0.55,
        )
    return tracker


# ---------- 本地 USB 摄像头捕获 ----------
class CameraManager:
    """本地 USB 摄像头管理器 — 引用计数 + 后台线程读帧，支持切换设备"""

    def __init__(self):
        self.cap: cv2.VideoCapture | None = None
        self._current_device: int = -1
        self._refcount: int = 0
        self._lock = asyncio.Lock()

        # 后台高速读帧线程
        self._bg_thread: threading.Thread | None = None
        self._bg_running = False
        self._bg_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._loop = asyncio.get_event_loop()

    def _bg_reader_loop(self):
        """后台线程：持续高速读帧，只保留最新帧"""
        logger.info("USB 摄像头后台读帧线程已启动")
        while self._bg_running:
            cap = self.cap
            if cap is None or not cap.isOpened():
                time.sleep(0.05)
                continue
            ret, frame = cap.read()
            if ret and frame is not None:
                with self._bg_lock:
                    self._latest_frame = frame
        logger.info("USB 摄像头后台读帧线程已退出")

    async def acquire(self, device_id: int = 0) -> bool:
        """获取摄像头引用，返回是否成功。切换设备时自动关闭旧的"""
        async with self._lock:
            # 同一设备已打开，仅增加引用计数
            if self.cap is not None and self.cap.isOpened() and self._current_device == device_id and self._bg_running:
                self._refcount += 1
                logger.info(f"摄像头引用 +1 (当前 {self._refcount} 连接, device={device_id})")
                return True

            # 不同设备或未打开，先关闭旧的再开新的
            await self._close_unlocked()

            backends = [
                (cv2.CAP_DSHOW, "DSHOW"),
                (cv2.CAP_MSMF, "MSMF"),
                (cv2.CAP_ANY, "DEFAULT"),
            ]
            for backend, name in backends:
                try:
                    cap = cv2.VideoCapture(device_id, backend)
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FPS, 30)
                        ret, _ = cap.read()
                        if ret:
                            self.cap = cap
                            self._current_device = device_id
                            self._refcount = 1

                            # 启动后台高速读帧线程
                            self._bg_running = True
                            with self._bg_lock:
                                self._latest_frame = None
                            self._bg_thread = threading.Thread(target=self._bg_reader_loop, daemon=True)
                            self._bg_thread.start()

                            logger.info(f"✓ 摄像头已打开 (device={device_id}, backend={name})")
                            return True
                        cap.release()
                except Exception:
                    continue

            logger.warning(f"✗ 无法打开摄像头 device={device_id}")
            return False

    async def read_frame(self) -> np.ndarray | None:
        """从后台线程取最新帧（零延迟）"""
        with self._bg_lock:
            frame = self._latest_frame
        return frame.copy() if frame is not None else None

    async def _close_unlocked(self):
        """释放资源（调用方需持有 _lock）"""
        # 停止后台线程
        self._bg_running = False
        if self._bg_thread and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2)
        self._bg_thread = None
        with self._bg_lock:
            self._latest_frame = None

        old_cap = self.cap
        self.cap = None
        self._current_device = -1
        self._refcount = 0
        if old_cap is not None:
            try:
                old_cap.release()
            except Exception:
                pass

    async def release(self):
        """释放摄像头引用，计数归零时才真正关闭"""
        async with self._lock:
            self._refcount = max(0, self._refcount - 1)
            logger.info(f"摄像头引用 -1 (当前 {self._refcount} 连接)")
            if self._refcount <= 0:
                await self._close_unlocked()
                logger.info("摄像头已关闭")


camera = CameraManager()


# ---------- IP 摄像头（RTSP）管理器 ----------
class IpCameraManager:
    """IP 摄像头管理器 — 支持 RTSP 协议的网络摄像头（如大华、海康等）

    优化策略:
      1. RTSP 强制走 TCP (解决 UDP 丢包花屏)
      2. 后台线程持续高速读帧，主线程只取最新帧 (消除缓冲积压卡顿)
      3. FFMPEG 低延迟选项 (nobuffer, low_delay, analyzeduration=0)
      4. 帧完整性校验 (丢弃花屏/损坏帧)
      5. 断流自动重连 (最多 3 次)
    """

    def __init__(self):
        self._cameras: dict[str, dict] = {}       # id -> {name, rtsp_url, created_at}
        self._cap: cv2.VideoCapture | None = None
        self._current_id: str | None = None
        self._refcount: int = 0
        self._lock = asyncio.Lock()
        self._loop = asyncio.get_event_loop()
        self._reconnect_attempts = 0
        self._max_reconnect = 3

        # 后台高速读帧线程 — 持续拉流，只保留最新帧，消除缓冲积压
        self._bg_thread: threading.Thread | None = None
        self._bg_running = False
        self._bg_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._consecutive_read_failures = 0
        self._last_valid_frame: np.ndarray | None = None  # 保留最后一帧用于重连过渡

    def _build_rtsp_url(self, raw_url: str) -> str:
        """为 RTSP URL 追加 TCP 传输 + 大华兼容参数"""
        sep = "&" if "?" in raw_url else "?"
        url = raw_url
        # TCP 传输（UDP 在大华上极易丢包花屏）
        if "rtsp_transport" not in url and "rtspTransport" not in url:
            url = f"{url}{sep}rtsp_transport=tcp"
        # 大华设备建议参数
        if "unicast" not in url:
            url = f"{url}&unicast=true"
        return url

    async def _open_capture(self, rtsp_url: str) -> cv2.VideoCapture | None:
        """在线程池中打开 RTSP 流 — 优先硬件解码，回退软件 + 大缓冲"""
        def _open():
            tcp_url = self._build_rtsp_url(rtsp_url)
            logger.info(f"RTSP 连接: {tcp_url[:140]}...")

            # 策略1: 尝试 CUDA 硬件解码（NVIDIA GPU 对 HEVC 容错性远好于软解）
            old_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|"
                "hwaccel;cuda|hwaccel_output_format;cuda|"
                "fflags;discardcorrupt"
            )
            try:
                cap = cv2.VideoCapture(tcp_url, cv2.CAP_FFMPEG)
            finally:
                if old_opts:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_opts
                else:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)

            # 策略2: CUDA 不可用时回退软件解码 + 大缓冲
            if not cap.isOpened():
                logger.info("CUDA 硬解不可用，回退软件解码")
                old_opts2 = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|"
                    "fflags;discardcorrupt|"
                    "strict;experimental"
                )
                try:
                    cap = cv2.VideoCapture(tcp_url, cv2.CAP_FFMPEG)
                finally:
                    if old_opts2:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_opts2
                    else:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)

            if not cap.isOpened():
                logger.warning(f"✗ RTSP 流打开失败")
                return None

            # HEVC 长 GOP 需要大缓冲保留参考帧
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 50)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)

            # 排空初始缓冲帧，确保已拿到完整 IDR GOP
            logger.info("排空初始缓冲帧...")
            drain_ok = False
            for i in range(80):  # 最多排 80 帧 (~3 秒)
                ret, f = cap.read()
                if ret and f is not None and self._is_frame_valid(f):
                    drain_ok = True
                    break  # 拿到第一帧有效帧即可
            if not drain_ok:
                logger.warning(f"✗ 初始排空失败，无有效帧")
                cap.release()
                return None
            logger.info("✓ RTSP 流就绪")

            return cap

        return await self._loop.run_in_executor(None, _open)

    def register(self, name: str, rtsp_url: str) -> str:
        """注册一个 IP 摄像头，返回 camera_id。相同 RTSP URL 不重复注册"""
        # 去重：相同 RTSP URL 返回已有 ID
        for cid, info in self._cameras.items():
            if info["rtsp_url"] == rtsp_url:
                logger.info(f"IP 摄像头已存在: {name} → {cid}")
                return cid
        cam_id = str(uuid.uuid4())[:8]
        self._cameras[cam_id] = {
            "name": name,
            "rtsp_url": rtsp_url,
            "created_at": time.time(),
        }
        logger.info(f"✓ 已注册 IP 摄像头: {name} ({rtsp_url})")
        return cam_id

    def unregister(self, cam_id: str) -> bool:
        if cam_id not in self._cameras:
            return False
        del self._cameras[cam_id]
        logger.info(f"✗ 已删除 IP 摄像头 {cam_id}")
        return True

    def list_cameras(self) -> list[dict]:
        return [
            {
                "id": cid,
                "name": info["name"],
                "rtsp_url": info["rtsp_url"],
                "created_at": info["created_at"],
            }
            for cid, info in self._cameras.items()
        ]

    # ---------- 后台高速读帧线程 ----------

    def _bg_reader_loop(self):
        """后台线程：持续高速读帧，只保留最新一帧，彻底消除缓冲积压"""
        logger.info("后台读帧线程已启动")
        while self._bg_running:
            cap = self._cap  # 快照引用，避免中途被置 None
            if cap is None or not cap.isOpened():
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                self._consecutive_read_failures += 1
                time.sleep(0.02)
                continue

            # 帧完整性校验
            if not self._is_frame_valid(frame):
                self._consecutive_read_failures += 1
                if self._consecutive_read_failures == 1:
                    logger.warning("检测到无效帧（花屏/灰帧/解码失败），等待恢复...")
                time.sleep(0.02)
                continue

            self._consecutive_read_failures = 0
            with self._bg_lock:
                self._latest_frame = frame

        logger.info("后台读帧线程已退出")

    def _is_frame_valid(self, frame: np.ndarray) -> bool:
        """帧完整性校验：检测是否花屏/损坏/HEVC解码失败灰帧"""
        if frame is None:
            return False
        h, w = frame.shape[:2]
        if h < 10 or w < 10:
            return False

        mean_val = float(frame.mean())
        std_val = float(frame.std())

        # 纯黑帧
        if std_val < 1.0 and mean_val < 5:
            return False

        # HEVC 解码失败灰帧/绿帧（近乎单一色调，方差极低）
        # 正常画面即使静止也有传感器噪点 std>2，灰帧 std<0.5
        if std_val < 1.5:
            return False

        # 过曝花屏（行间剧烈跳变）
        if h >= 2:
            row_diff = cv2.absdiff(frame[0, :, :], frame[1, :, :]).mean()
            if row_diff > 250 and mean_val > 200:
                return False

        return True

    async def acquire(self, cam_id: str) -> bool:
        """连接到指定 IP 摄像头的 RTSP 流"""
        async with self._lock:
            if cam_id not in self._cameras:
                return False

            # 同一摄像头已打开，增加引用
            if self._cap is not None and self._cap.isOpened() and self._current_id == cam_id and self._bg_running:
                self._refcount += 1
                logger.info(f"IP 摄像头引用 +1 (当前 {self._refcount} 连接, id={cam_id})")
                return True

            # 不同摄像头，关闭旧的
            await self._close_unlocked()

            rtsp_url = self._cameras[cam_id]["rtsp_url"]
            logger.info(f"正在连接 IP 摄像头: {rtsp_url}")

            cap = await self._open_capture(rtsp_url)
            if cap is None:
                logger.warning(f"✗ 无法打开 RTSP 流: {rtsp_url}")
                return False

            self._cap = cap
            self._current_id = cam_id
            self._refcount = 1
            self._reconnect_attempts = 0
            self._consecutive_read_failures = 0

            # 启动后台高速读帧线程
            self._bg_running = True
            with self._bg_lock:
                self._latest_frame = None
            self._bg_thread = threading.Thread(target=self._bg_reader_loop, daemon=True)
            self._bg_thread.start()

            logger.info(f"✓ IP 摄像头已连接: {self._cameras[cam_id]['name']}")
            return True

    async def read_frame(self) -> np.ndarray | None:
        """获取最新帧（后台线程持续读取，此处零延迟取帧）"""
        # 从后台线程获取最新帧（不清理，返回副本；后台线程会持续覆写）
        with self._bg_lock:
            frame = self._latest_frame

        if frame is not None:
            return frame.copy()

        # 无帧：检查是否后台线程连续失败（断流），触发重连
        if self._consecutive_read_failures > 150:  # 约 3+ 秒无有效帧（后台线程每 ~20ms 读一次）
            logger.warning("IP 摄像头断流，尝试重连...")
            return await self._try_reconnect()

        return None

    async def _try_reconnect(self) -> np.ndarray | None:
        """断流重连：停止后台线程 → 重新打开 RTSP → 启动新线程"""
        async with self._lock:
            if not self._current_id or self._reconnect_attempts >= self._max_reconnect:
                return None

            self._reconnect_attempts += 1
            logger.info(f"重连第 {self._reconnect_attempts}/{self._max_reconnect} 次...")

            # 停止旧的后台线程
            self._bg_running = False
            if self._bg_thread and self._bg_thread.is_alive():
                self._bg_thread.join(timeout=2)

            # 关闭旧 cap
            old_cap = self._cap
            self._cap = None
            if old_cap is not None:
                def _release(cap=old_cap):
                    try:
                        cap.release()
                    except Exception:
                        pass
                await self._loop.run_in_executor(None, _release)

            rtsp_url = self._cameras[self._current_id]["rtsp_url"]
            cap = await self._open_capture(rtsp_url)
            if cap is None:
                logger.warning(f"重连失败: 无法打开 RTSP 流")
                return None

            self._cap = cap
            self._consecutive_read_failures = 0

            # 启动新的后台线程
            self._bg_running = True
            with self._bg_lock:
                self._latest_frame = None
            self._bg_thread = threading.Thread(target=self._bg_reader_loop, daemon=True)
            self._bg_thread.start()

            self._reconnect_attempts = 0
            logger.info("✓ 重连成功")

        # 等待后台线程产出第一帧
        for _ in range(50):  # 最多等 1 秒
            await asyncio.sleep(0.02)
            with self._bg_lock:
                frame = self._latest_frame
                self._latest_frame = None
            if frame is not None:
                return frame

        return None

    async def _close_unlocked(self):
        """释放资源（调用方需持有 _lock）"""
        # 停止后台读帧线程
        self._bg_running = False
        if self._bg_thread and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2)
        self._bg_thread = None

        # 清空最新帧
        with self._bg_lock:
            self._latest_frame = None

        old_cap = self._cap
        self._cap = None
        self._current_id = None
        if old_cap is not None:
            def _release(cap=old_cap):
                try:
                    cap.release()
                except Exception:
                    pass
            await self._loop.run_in_executor(None, _release)

    async def release(self):
        async with self._lock:
            self._refcount = max(0, self._refcount - 1)
            logger.info(f"IP 摄像头引用 -1 (当前 {self._refcount} 连接)")
            if self._refcount <= 0:
                await self._close_unlocked()
                logger.info("IP 摄像头已关闭")

    def test_connection(self, rtsp_url: str, timeout_sec: int = 5) -> bool:
        """测试 RTSP 连接是否可用（同步）"""
        try:
            tcp_url = self._build_rtsp_url(rtsp_url)
            old_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            try:
                cap = cv2.VideoCapture(tcp_url, cv2.CAP_FFMPEG)
            finally:
                if old_opts:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_opts
                else:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)

            if not cap.isOpened():
                return False
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 10)
            ret, frame = cap.read()
            cap.release()
            return ret and frame is not None and self._is_frame_valid(frame)
        except Exception:
            return False


ip_camera = IpCameraManager()
dahua_mgr = DahuaCameraManager()

# 预注册大华摄像头（通过官方 SDK，不走 RTSP）
# 注意：大华 SDK 通道是 0-indexed，前端显示通道1对应 channel=0
_dahua_cam_id = dahua_mgr.register(
    name="大华摄像头",
    ip="192.168.1.108", port=37777,
    username="admin", password="admin111",
    channel=0, subtype=0,
)

# 同时保留 RTSP 注册（作为备选）
_dahua_rtsp_id = ip_camera.register(
    name="大华摄像头 RTSP (192.168.1.108)",
    rtsp_url="rtsp://admin:admin111@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0",
)


# ---------- REST API ----------

@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/cameras")
async def list_cameras():
    """枚举可用的电脑摄像头"""
    cameras = []
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            # 尝试获取摄像头名称
            name = f"摄像头 {i}"
            try:
                backend_name = cap.getBackendName()
                if backend_name:
                    name = f"{name} ({backend_name})"
            except Exception:
                pass
            cameras.append({"id": i, "name": name})
            cap.release()
    return {"cameras": cameras, "count": len(cameras)}


@app.post("/api/reference/upload")
async def upload_reference(file: UploadFile = File(...)):
    """上传参考人脸图片，自动检测多脸并分别入库"""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse({"error": "无法解码图片"}, status_code=400)

        t = get_tracker()
        raw_name = file.filename or "unknown"
        name = Path(raw_name).stem
        imported = t.add_reference_face(name, img)

        if not imported:
            return JSONResponse({"error": "未在图片中检测到人脸"}, status_code=400)

        return {
            "success": True,
            "names": imported,
            "count": len(imported),
            "total_references": len(t.list_reference_names()),
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/reference/list")
async def list_references():
    t = get_tracker()
    refs = t.list_reference_names()
    # refs is list of {"name": str, "thumbnail": base64_str}
    count = len(refs)
    return {"references": refs, "count": count}


@app.get("/api/reference/{name}/image")
async def get_reference_image(name: str):
    """获取参考人脸的大图 (base64 JPEG)"""
    t = get_tracker()
    img = t.get_reference_image(name)
    if img is None:
        return JSONResponse({"error": "未找到该参考人脸"}, status_code=404)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"name": name, "image": f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"}


@app.delete("/api/reference/{name}")
async def delete_reference(name: str):
    t = get_tracker()
    t.remove_reference_face(name)
    return {"success": True}


@app.put("/api/reference/{name}/rename")
async def rename_reference(name: str, request: Request):
    """重命名参考人脸: {"new_name": "xxx"}"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体格式错误"}, status_code=400)
    new_name = body.get("new_name", "").strip()
    if not new_name:
        return JSONResponse({"error": "新名称不能为空"}, status_code=400)
    t = get_tracker()
    if not t.rename_reference_face(name, new_name):
        return JSONResponse({"error": "重命名失败（原名称不存在或新名称已占用）"}, status_code=400)
    return {"success": True, "old_name": name, "new_name": new_name}


# ---------- IP 摄像头（RTSP）API ----------

@app.get("/api/ip_cameras")
async def list_ip_cameras():
    """列出所有已注册的 IP 摄像头"""
    cams = ip_camera.list_cameras()
    return {"cameras": cams, "count": len(cams)}


@app.post("/api/ip_cameras")
async def add_ip_camera(request: Request):
    """注册一个新的 IP 摄像头（RTSP）
    请求体: {"name": "大华门口", "ip": "192.168.1.108", "port": 554,
             "username": "admin", "password": "admin111", "channel": 1, "subtype": 0}
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体格式错误"}, status_code=400)

    name = body.get("name", "").strip()
    ip = body.get("ip", "").strip()
    port = body.get("port", 554)
    username = body.get("username", "admin")
    password = body.get("password", "")
    channel = body.get("channel", 1)
    subtype = body.get("subtype", 0)

    if not name or not ip:
        return JSONResponse({"error": "名称和 IP 不能为空"}, status_code=400)

    # 构建 RTSP URL (大华格式)
    rtsp_url = f"rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel={channel}&subtype={subtype}"

    # 可选：测试连接
    test_result = ip_camera.test_connection(rtsp_url)
    logger.info(f"IP 摄像头连接测试 ({name}): {'✓' if test_result else '✗'}")

    cam_id = ip_camera.register(name, rtsp_url)
    return {
        "success": True,
        "id": cam_id,
        "name": name,
        "rtsp_url": rtsp_url,
        "connection_test": test_result,
    }


@app.delete("/api/ip_cameras/{cam_id}")
async def delete_ip_camera(cam_id: str):
    if ip_camera.unregister(cam_id):
        return {"success": True}
    return JSONResponse({"error": "未找到该摄像头"}, status_code=404)


@app.post("/api/ip_cameras/test")
async def test_ip_camera(request: Request):
    """测试 RTSP 连接是否可用（不注册）"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体格式错误"}, status_code=400)

    ip = body.get("ip", "").strip()
    port = body.get("port", 554)
    username = body.get("username", "admin")
    password = body.get("password", "")
    channel = body.get("channel", 1)
    subtype = body.get("subtype", 0)

    if not ip:
        return JSONResponse({"error": "IP 不能为空"}, status_code=400)

    rtsp_url = f"rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel={channel}&subtype={subtype}"
    result = ip_camera.test_connection(rtsp_url)

    return {
        "success": result,
        "rtsp_url": rtsp_url,
        "message": "连接成功" if result else "无法连接到摄像头，请检查 IP、端口、账号密码是否正确",
    }


# ---------- 大华官方 SDK API ----------

@app.get("/api/dahua_cameras")
async def list_dahua_cameras():
    cams = dahua_mgr.list_cameras()
    return {"cameras": cams, "count": len(cams)}


@app.post("/api/dahua_cameras")
async def add_dahua_camera(request: Request):
    """注册大华摄像头（通过官方 SDK，不走 RTSP）"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体格式错误"}, status_code=400)

    name = body.get("name", "").strip()
    ip = body.get("ip", "").strip()
    port = body.get("port", 37777)
    username = body.get("username", "admin")
    password = body.get("password", "")
    channel = body.get("channel", 1)
    subtype = body.get("subtype", 0)

    if not name or not ip:
        return JSONResponse({"error": "名称和 IP 不能为空"}, status_code=400)

    cam_id = dahua_mgr.register(name, ip, port, username, password, channel, subtype)

    # 快速测试连接
    ok = dahua_mgr.connect(cam_id)
    dahua_mgr.disconnect(cam_id)

    return {
        "success": True,
        "id": cam_id,
        "name": name,
        "ip": ip,
        "port": port,
        "connection_test": ok,
    }


@app.delete("/api/dahua_cameras/{cam_id}")
async def delete_dahua_camera(cam_id: str):
    if dahua_mgr.unregister(cam_id):
        return {"success": True}
    return JSONResponse({"error": "未找到该摄像头"}, status_code=404)


# ---------- WebSocket 视频流 ----------

# 全局线程池，避免每个 handler 重复创建
import concurrent.futures
_ai_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="ai")

# 视频编码：原生分辨率，不缩放（前端自适应）
_JPEG_ENCODE_FLAGS = [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_OPTIMIZE, 1]


def _encode_frame(drawn: np.ndarray) -> bytes:
    """编码帧为 JPEG 字节：原生分辨率，渐进式 JPEG 编码"""
    h, w = drawn.shape[:2]
    # 不缩放，保持摄像头原生分辨率

    # 渐进式 JPEG 编码 (优化霍夫曼表)
    params = list(_JPEG_ENCODE_FLAGS)
    _, buffer = cv2.imencode(".jpg", drawn, params)

    # 自适应质量：超过 500KB 降质重编（1080p 帧较大）
    if len(buffer) > 500 * 1024:
        params[1] = 35  # 降低质量
        _, buffer = cv2.imencode(".jpg", drawn, params)

    return buffer.tobytes()


def _ai_process(frame: np.ndarray, t: FaceTracker) -> tuple[list, bytes]:
    """AI 处理（在线程池中执行）：检测 + 绘图 + 缩放编码"""
    faces = t.process_frame(frame)
    drawn = t.draw_results(frame, faces)
    jpeg_bytes = _encode_frame(drawn)
    return faces, jpeg_bytes


async def _process_and_send(websocket: WebSocket, frame: np.ndarray, t: FaceTracker):
    """处理单帧：AI 在线程池执行，发送在事件循环"""
    loop = asyncio.get_event_loop()
    faces, jpeg_bytes = await loop.run_in_executor(_ai_executor, _ai_process, frame, t)

    # 二进制帧：直接发 JPEG 字节
    await websocket.send_bytes(jpeg_bytes)

    # 文本帧：人脸数据
    face_data = [
        {
            "track_id": f.track_id,
            "bbox": list(f.bbox),
            "label": f.label,
            "box_type": f.box_type,
            "parent_track_id": f.parent_track_id,
            "matched_ref": f.matched_ref,
            "confidence": round(f.confidence, 3),
        }
        for f in faces
    ]
    await websocket.send_json({
        "faces": face_data,
        "ref_count": len(t.list_reference_names()),
    })


@app.websocket("/ws/video")
async def video_stream(websocket: WebSocket):
    """电脑摄像头视频流 — 后台线程读帧 + 线程池 AI + 跳帧"""
    device_id = int(websocket.query_params.get("device_id", "0"))
    await websocket.accept()
    t = get_tracker()

    ok = await camera.acquire(device_id)
    if not ok:
        await websocket.send_json({"error": f"无法打开摄像头 device={device_id}"})
        await websocket.close()
        return

    try:
        frame_count = 0
        processing = False  # 跳帧标志：AI 处理中则跳过新帧
        while True:
            # 检测客户端消息
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                if msg == "stop":
                    break
                if msg == "ping":
                    continue
            except asyncio.TimeoutError:
                pass
            except (WebSocketDisconnect, RuntimeError):
                break

            # 正在处理上一帧，跳过新帧避免积压
            if processing:
                await asyncio.sleep(0.01)
                continue

            frame = await camera.read_frame()
            if frame is None:
                await asyncio.sleep(0.02)
                continue

            processing = True
            try:
                await _process_and_send(websocket, frame, t)
            except (WebSocketDisconnect, RuntimeError):
                break
            except Exception as frame_err:
                logger.warning(f"Frame error (skipped): {type(frame_err).__name__}: {frame_err}")
            finally:
                processing = False

            frame_count += 1
            if frame_count % 100 == 0:
                try:
                    await websocket.send_json({"heartbeat": True})
                except Exception:
                    pass

            # 微量让出，让事件循环处理其他任务
            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error: {type(e).__name__}: {e}")
        import traceback as _tb2
        _tb2.print_exc()
    finally:
        await camera.release()


@app.websocket("/ws/browser_video")
async def browser_video_stream(websocket: WebSocket):
    """浏览器摄像头视频流 — 前端捕获帧后发到后端处理，线程池 AI + 跳帧"""
    await websocket.accept()
    t = get_tracker()

    try:
        processing = False
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=5.0)

                if "text" in msg:
                    text = msg["text"]
                    if text == "stop":
                        break
                    if text == "ping":
                        continue
                    continue

                # 二进制消息：JPEG 图片
                if "bytes" in msg:
                    if processing:
                        continue  # 跳帧

                    img_bytes = msg["bytes"]
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue

                    processing = True
                    try:
                        await _process_and_send(websocket, frame, t)
                    except (WebSocketDisconnect, RuntimeError):
                        return
                    except Exception as frame_err:
                        logger.warning(f"Frame error (skipped): {type(frame_err).__name__}: {frame_err}")
                    finally:
                        processing = False

            except asyncio.TimeoutError:
                await websocket.send_json({"heartbeat": True})
                continue

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Browser WS error: {type(e).__name__}: {e}")
        import traceback as _tb2
        _tb2.print_exc()


@app.websocket("/ws/ip_camera/{cam_id}")
async def ip_camera_stream(websocket: WebSocket, cam_id: str):
    """IP 摄像头（RTSP）视频流 — 后台线程读帧 + 线程池 AI + 跳帧"""
    await websocket.accept()
    t = get_tracker()

    ok = await ip_camera.acquire(cam_id)
    if not ok:
        try:
            await websocket.send_json({"error": f"无法连接 IP 摄像头 {cam_id}"})
        except Exception:
            pass
        try:
            await websocket.close()
        except Exception:
            pass
        return

    try:
        frame_count = 0
        consecutive_failures = 0
        processing = False
        while True:
            # 检测客户端断开
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                if msg == "stop":
                    break
                if msg == "ping":
                    continue
            except asyncio.TimeoutError:
                pass
            except (WebSocketDisconnect, RuntimeError):
                break

            # 跳帧
            if processing:
                await asyncio.sleep(0.01)
                continue

            frame = await ip_camera.read_frame()
            if frame is None:
                consecutive_failures += 1
                if consecutive_failures > 200:
                    logger.warning(f"IP 摄像头超过 {consecutive_failures} 次无帧，断开")
                    break
                await asyncio.sleep(0.02)
                continue

            consecutive_failures = 0

            processing = True
            try:
                await _process_and_send(websocket, frame, t)
            except (WebSocketDisconnect, RuntimeError):
                break
            except Exception as frame_err:
                logger.warning(f"Frame error (skipped): {type(frame_err).__name__}: {frame_err}")
            finally:
                processing = False

            frame_count += 1
            if frame_count % 100 == 0:
                try:
                    await websocket.send_json({"heartbeat": True})
                except (WebSocketDisconnect, RuntimeError):
                    break
                except Exception:
                    pass

            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"IP Camera WS error: {type(e).__name__}: {e}")
    finally:
        await ip_camera.release()


@app.websocket("/ws/dahua_camera/{cam_id}")
async def dahua_camera_stream(websocket: WebSocket, cam_id: str):
    """大华摄像头视频流 — 官方 SDK 拉流 + 解码 YUV → BGR"""
    await websocket.accept()
    t = get_tracker()

    ok = dahua_mgr.connect(cam_id)
    if not ok:
        try:
            await websocket.send_json({"error": f"无法连接大华摄像头 {cam_id}"})
        except Exception:
            pass
        try:
            await websocket.close()
        except Exception:
            pass
        return

    try:
        frame_count = 0
        consecutive_failures = 0
        processing = False
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                if msg == "stop":
                    break
                if msg == "ping":
                    continue
            except asyncio.TimeoutError:
                pass
            except (WebSocketDisconnect, RuntimeError):
                break

            if processing:
                await asyncio.sleep(0.01)
                continue

            frame = await asyncio.get_event_loop().run_in_executor(
                None, dahua_mgr.read_frame, cam_id
            )
            if frame is None:
                consecutive_failures += 1
                if consecutive_failures > 200:
                    break
                await asyncio.sleep(0.02)
                continue

            consecutive_failures = 0

            processing = True
            try:
                await _process_and_send(websocket, frame, t)
            except (WebSocketDisconnect, RuntimeError):
                break
            except Exception as frame_err:
                logger.warning(f"Frame error (skipped): {type(frame_err).__name__}: {frame_err}")
            finally:
                processing = False

            frame_count += 1
            if frame_count % 100 == 0:
                try:
                    await websocket.send_json({"heartbeat": True})
                except (WebSocketDisconnect, RuntimeError):
                    break
                except Exception:
                    pass

            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Dahua Camera WS error: {type(e).__name__}: {e}")
    finally:
        dahua_mgr.disconnect(cam_id)


@app.get("/")
async def root():
    """返回前端 HTML"""
    html_path = FRONTEND_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8765, reload=True)
