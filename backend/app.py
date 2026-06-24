"""
FastAPI 后端 —— 提供摄像头视频流 + 人脸追踪 + 参考图管理
"""
import asyncio
import base64
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from face_tracker import FaceTracker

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


# ---------- 摄像头捕获 ----------
class CameraManager:
    """摄像头管理器 — 引用计数，支持切换设备"""

    def __init__(self):
        self.cap: cv2.VideoCapture | None = None
        self._current_device: int = -1
        self._refcount: int = 0
        self._lock = asyncio.Lock()

    async def acquire(self, device_id: int = 0) -> bool:
        """获取摄像头引用，返回是否成功。切换设备时自动关闭旧的"""
        async with self._lock:
            # 同一设备已打开，仅增加引用计数
            if self.cap is not None and self.cap.isOpened() and self._current_device == device_id:
                self._refcount += 1
                logger.info(f"摄像头引用 +1 (当前 {self._refcount} 连接, device={device_id})")
                return True

            # 不同设备或未打开，先关闭旧的再开新的
            if self.cap is not None:
                self.cap.release()
                self.cap = None
                self._refcount = 0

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
                            logger.info(f"✓ 摄像头已打开 (device={device_id}, backend={name})")
                            return True
                        cap.release()
                except Exception:
                    continue

            logger.warning(f"✗ 无法打开摄像头 device={device_id}")
            return False

    async def read_frame(self) -> np.ndarray | None:
        async with self._lock:
            if self.cap is None or not self.cap.isOpened():
                return None
            ret, frame = self.cap.read()
            if not ret:
                return None
            return frame

    async def release(self):
        """释放摄像头引用，计数归零时才真正关闭"""
        async with self._lock:
            self._refcount = max(0, self._refcount - 1)
            logger.info(f"摄像头引用 -1 (当前 {self._refcount} 连接)")
            if self._refcount <= 0 and self.cap is not None:
                self.cap.release()
                self.cap = None
                self._refcount = 0
                logger.info("摄像头已关闭")


camera = CameraManager()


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


# ---------- WebSocket 视频流 ----------

async def _process_and_send(websocket: WebSocket, frame: np.ndarray, t: FaceTracker):
    """处理单帧：JPEG 二进制发图 + JSON 文本发人脸数据"""
    faces = t.process_frame(frame)
    drawn = t.draw_results(frame, faces)

    _, buffer = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 50])
    if len(buffer) > 400 * 1024:
        _, buffer = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 30])

    # 二进制帧：直接发 JPEG 字节，无 base64 开销
    await websocket.send_bytes(buffer.tobytes())

    # 文本帧：人脸数据
    face_data = []
    for f in faces:
        face_data.append({
            "track_id": f.track_id,
            "bbox": list(f.bbox),
            "label": f.label,
            "box_type": f.box_type,
            "parent_track_id": f.parent_track_id,
            "matched_ref": f.matched_ref,
            "confidence": round(f.confidence, 3),
        })

    await websocket.send_json({
        "faces": face_data,
        "ref_count": len(t.list_reference_names()),
    })


@app.websocket("/ws/video")
async def video_stream(websocket: WebSocket):
    """电脑摄像头视频流 — 后端通过 OpenCV 捕获"""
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
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                if msg == "stop":
                    break
                if msg == "ping":
                    continue
            except asyncio.TimeoutError:
                pass

            frame = await camera.read_frame()
            if frame is None:
                await asyncio.sleep(0.05)
                continue

            try:
                await _process_and_send(websocket, frame, t)
            except Exception as frame_err:
                logger.warning(f"Frame error (skipped): {type(frame_err).__name__}: {frame_err}")
                import traceback as _tb
                _tb.print_exc()
                await asyncio.sleep(0.1)
                continue

            frame_count += 1
            if frame_count % 100 == 0:
                try:
                    await websocket.send_json({"heartbeat": True})
                except Exception:
                    pass

            await asyncio.sleep(0.05)  # ~20 FPS，防止帧积压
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
    """浏览器摄像头视频流 — 前端捕获二进制 JPEG 帧后发到后端处理"""
    await websocket.accept()
    t = get_tracker()

    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=5.0)

                # 文本消息：stop / ping
                if "text" in msg:
                    text = msg["text"]
                    if text == "stop":
                        break
                    if text == "ping":
                        continue
                    continue

                # 二进制消息：JPEG 图片
                if "bytes" in msg:
                    img_bytes = msg["bytes"]
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    await _process_and_send(websocket, frame, t)

            except asyncio.TimeoutError:
                await websocket.send_json({"heartbeat": True})
                continue

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Browser WS error: {type(e).__name__}: {e}")
        import traceback as _tb2
        _tb2.print_exc()


@app.get("/")
async def root():
    """返回前端 HTML"""
    html_path = FRONTEND_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8765, reload=True)
