"""
Face Tracker 核心模块 —— YOLO 人体检测 + InsightFace 人脸识别 + GPU 加速
双引擎架构:
  1. YOLO 检测人体 (person)，提供追踪框 → 显示给用户看
  2. InsightFace 检测+识别人脸 → 提取特征并匹配参考库
  3. 两路结果通过 IoU 对齐，YOLO 框上标注匹配到的身份
"""
import os
import ssl
import base64
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from dataclasses import dataclass
from typing import Optional
import logging

# PIL 中文字体渲染
from PIL import Image, ImageDraw, ImageFont
_FONT_PATH = None
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}
for _candidate in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if os.path.exists(_candidate):
        _FONT_PATH = _candidate
        break

def _get_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = ImageFont.truetype(_FONT_PATH, size) if _FONT_PATH else ImageFont.load_default()  # type: ignore[assignment]
    return _FONT_CACHE[size]  # type: ignore[return-value]

def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)

# 企业网络 SSL 绕过
ssl._create_default_https_context = ssl._create_unverified_context
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

# Monkey-patch requests 库禁用 SSL 验证 (InsightFace 内部使用)
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import requests as _requests
from requests.adapters import HTTPAdapter as _HTTPAdapter
_orig_send = _HTTPAdapter.send
def _patched_send(self, request, **kwargs):
    kwargs.setdefault("verify", False)
    return _orig_send(self, request, **kwargs)
_HTTPAdapter.send = _patched_send  # type: ignore[method-assign]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FaceTracker")


@dataclass
class TrackedFace:
    """被追踪的人脸信息"""
    track_id: int
    bbox: tuple          # (x1, y1, x2, y2)
    label: str           # 显示标签
    box_type: str = "face"   # "person" = 人体框, "face" = 人脸框
    parent_track_id: int = -1  # 所属人体框 track_id (-1 表示无)
    embedding: Optional[np.ndarray] = None
    matched_ref: Optional[str] = None
    confidence: float = 0.0


class FaceTracker:
    """YOLO(人体框) + InsightFace(人脸检测+识别) + IoU跟踪"""

    # COCO 数据集中 "person" 的类别 ID = 0
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        yolo_model: str = "yolo11n.pt",
        detection_size: tuple = (640, 640),
        match_threshold: float = 0.55,
    ):
        self.match_threshold = match_threshold
        self.detection_size = detection_size

        # ---- 检测 GPU ----
        self._detect_gpu()

        # ---- YOLO 人体检测 ----
        logger.info(f"加载 YOLO 模型: {yolo_model}  (device={self._yolo_device})")
        self.yolo = YOLO(yolo_model)
        # 将 YOLO 模型移到对应设备
        if self._yolo_device != "cpu":
            self.yolo.to(self._yolo_device)

        # ---- InsightFace 人脸检测 + 识别 ----
        logger.info(f"初始化 InsightFace (providers={self._onnx_providers}, ctx={self._insight_ctx})")
        self.face_app = FaceAnalysis(
            name="buffalo_l",
            providers=self._onnx_providers,
            allowed_modules=["detection", "recognition"],
        )
        self.face_app.prepare(ctx_id=self._insight_ctx, det_size=detection_size)

        # ---- 参考人脸库 ----
        self.reference_faces: dict[str, np.ndarray] = {}          # name → embedding
        self.reference_thumbnails: dict[str, str] = {}            # name → base64 jpg (缩略图)
        self.reference_images: dict[str, np.ndarray] = {}         # name → 裁剪后的人脸原图 BGR

        # ---- 简单跟踪器 ----
        self._next_track_id = 0
        self._tracked: dict[int, TrackedFace] = {}  # 所有框的 IoU 追踪
        self._person_names: dict[int, str] = {}     # track_id → 本次运行时匹配到的名字

        logger.info("FaceTracker 初始化完成 ✓")

    def _detect_gpu(self):
        """检测 GPU 并配置对应的 provider 和设备
        YOLO: 使用 PyTorch CUDA
        InsightFace: onnxruntime provider 优先级 CUDA > DirectML > CPU
        """
        import onnxruntime as ort
        available_providers = ort.get_available_providers()

        cuda_available = torch.cuda.is_available()

        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"✓ CUDA 可用: {gpu_name}")
            self._yolo_device = "cuda:0"
        else:
            logger.warning("CUDA 不可用，YOLO 将使用 CPU")
            self._yolo_device = "cpu"

        # onnxruntime provider 选择：优先 CUDA，其次 DirectML，最后 CPU
        if "CUDAExecutionProvider" in available_providers:
            self._onnx_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._insight_ctx = 0
            logger.info("✓ onnxruntime: CUDAExecutionProvider")
        elif "DmlExecutionProvider" in available_providers:
            self._onnx_providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self._insight_ctx = 0  # DirectML 使用默认设备
            logger.info("✓ onnxruntime: DmlExecutionProvider (DirectML GPU)")
        else:
            self._onnx_providers = ["CPUExecutionProvider"]
            self._insight_ctx = -1  # CPU
            logger.warning("onnxruntime: 无 GPU provider，使用 CPU")

    # ---------- 参考人脸管理 ----------

    def add_reference_face(self, name: str, image_bgr: np.ndarray) -> list[str]:
        """导入参考人脸图片，自动检测所有人脸并分别入库（含缩略图+原图裁切）。
        返回导入成功的名称列表，如 ["Alice", "Alice_2", "Alice_3"]"""
        faces = self.face_app.get(image_bgr)
        if not faces:
            logger.warning(f"未在图片 '{name}' 中检测到人脸")
            return []

        imported = []
        h, w = image_bgr.shape[:2]
        faces_sorted = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )

        for i, face in enumerate(faces_sorted):
            face_name = name if i == 0 else f"{name}_{i+1}"
            self.reference_faces[face_name] = face.embedding

            # 裁剪人脸区域（扩展 20% 边距）
            x1, y1, x2, y2 = map(int, face.bbox)
            margin_w = int((x2 - x1) * 0.2)
            margin_h = int((y2 - y1) * 0.2)
            cx1 = max(0, x1 - margin_w)
            cy1 = max(0, y1 - margin_h)
            cx2 = min(w, x2 + margin_w)
            cy2 = min(h, y2 + margin_h)
            cropped = image_bgr[cy1:cy2, cx1:cx2]

            # 存原图
            self.reference_images[face_name] = cropped

            # 生成 48x48 缩略图 base64
            thumb = cv2.resize(cropped, (48, 48))
            _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self.reference_thumbnails[face_name] = base64.b64encode(buf).decode("utf-8")

            imported.append(face_name)
            logger.info(f"已导入参考人脸: {face_name}  (embedding 维度: {face.embedding.shape})")

        return imported

    def get_reference_thumbnail(self, name: str) -> str | None:
        """获取参考人脸的 base64 缩略图"""
        return self.reference_thumbnails.get(name)

    def get_reference_image(self, name: str) -> np.ndarray | None:
        """获取参考人脸的裁剪原图"""
        return self.reference_images.get(name)

    def rename_reference_face(self, old_name: str, new_name: str) -> bool:
        """重命名参考人脸（同步缩略图、原图、运行时标签）"""
        if old_name not in self.reference_faces:
            return False
        if new_name in self.reference_faces:
            return False
        self.reference_faces[new_name] = self.reference_faces.pop(old_name)
        if old_name in self.reference_thumbnails:
            self.reference_thumbnails[new_name] = self.reference_thumbnails.pop(old_name)
        if old_name in self.reference_images:
            self.reference_images[new_name] = self.reference_images.pop(old_name)
        for tid in list(self._person_names.keys()):
            if self._person_names[tid] == old_name:
                self._person_names[tid] = new_name
        logger.info(f"已重命名参考人脸: {old_name} → {new_name}")
        return True

    def remove_reference_face(self, name: str):
        self.reference_faces.pop(name, None)
        self.reference_thumbnails.pop(name, None)
        self.reference_images.pop(name, None)
        for tid in list(self._person_names.keys()):
            if self._person_names[tid] == name:
                del self._person_names[tid]
        logger.info(f"已移除参考人脸: {name}")

    def list_reference_names(self) -> list[dict]:
        """返回名称+缩略图列表"""
        return [
            {"name": name, "thumbnail": self.reference_thumbnails.get(name, "")}
            for name in self.reference_faces
        ]

    # ---------- 单帧处理 ----------

    def process_frame(self, frame_bgr: np.ndarray) -> list[TrackedFace]:
        """
        双引擎叠加处理:
          YOLO → 人体框 (person) ──────────────────→ 输出 person 框
          InsightFace → 人脸框+特征 → 匹配参考库 ──→ 输出 face 框 (叠加在 person 上)
          两路框同时显示，人物关系和匹配身份一目了然
        """
        results: list[TrackedFace] = []
        h, w = frame_bgr.shape[:2]

        # 1. YOLO 检测人体 (class 0 = person)
        yolo_results = self.yolo(frame_bgr, conf=0.35, iou=0.5, classes=[self.PERSON_CLASS_ID], verbose=False)

        person_boxes = []
        if yolo_results and yolo_results[0].boxes is not None:
            for box in yolo_results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id == self.PERSON_CLASS_ID:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    person_boxes.append((int(x1), int(y1), int(x2), int(y2), conf))

        # 2. InsightFace 检测 + 识别人脸
        ins_faces = self.face_app.get(frame_bgr)

        # 3. 先输出所有 YOLO 人体框 (底层) — 运行时 IoU 追踪保持 ID 稳定
        person_track_ids = {}  # person_idx → track_id
        for idx, (px1, py1, px2, py2, pconf) in enumerate(person_boxes):
            track_id = self._assign_track((px1, py1, px2, py2), box_type="person")
            person_track_ids[idx] = track_id

            # 本次运行时曾匹配过的名字（引用仍在才使用）
            persisted = self._person_names.get(track_id)
            if persisted and persisted in self.reference_faces:
                label = persisted
                matched = persisted
            else:
                label = f"Person_{track_id}"
                matched = None
                if track_id in self._person_names:
                    del self._person_names[track_id]

            results.append(TrackedFace(
                track_id=track_id,
                bbox=(px1, py1, px2, py2),
                label=label,
                box_type="person",
                matched_ref=matched,
                confidence=round(float(pconf), 3),
            ))

        # 4. 再输出人脸框 (叠加层)，在人身上的与人共用 ID
        for ins_face in ins_faces:
            ix1, iy1, ix2, iy2 = map(int, ins_face.bbox)
            embedding = getattr(ins_face, "embedding", None)

            # 人脸框中心
            fc_x = (ix1 + ix2) / 2
            fc_y = (iy1 + iy2) / 2

            # 找包含此人脸中心点的 YOLO 人体框
            best_person_idx = -1
            parent_tid = -1
            for idx, (px1, py1, px2, py2, _) in enumerate(person_boxes):
                if px1 <= fc_x <= px2 and py1 <= fc_y <= py2:
                    best_person_idx = idx
                    parent_tid = person_track_ids.get(idx, -1)
                    break

            # 匹配参考库
            matched_ref = None
            if embedding is not None and self.reference_faces:
                matched_ref = self._match_reference(embedding)

            # 人脸框 ID：在人身上则与人共用，否则独立追踪
            if parent_tid >= 0:
                face_track_id = parent_tid  # 共用人体框 ID
            else:
                face_track_id = self._assign_track((ix1, iy1, ix2, iy2), box_type="face")

            face_label = matched_ref if matched_ref else f"Face_{face_track_id}"
            face_conf = getattr(ins_face, "det_score", 0.9)

            # 把匹配名同步到关联的人体框 + 持久化（本次运行有效）
            if matched_ref and best_person_idx >= 0:
                pid = person_track_ids.get(best_person_idx)
                if pid is not None:
                    for r in results:
                        if r.track_id == pid and r.box_type == "person":
                            r.label = matched_ref
                            r.matched_ref = matched_ref
                            break
                    self._person_names[pid] = matched_ref

            results.append(TrackedFace(
                track_id=face_track_id,
                bbox=(ix1, iy1, ix2, iy2),
                label=face_label,
                box_type="face",
                parent_track_id=parent_tid,
                embedding=embedding,
                matched_ref=matched_ref,
                confidence=round(float(face_conf), 3),
            ))

        # 清理丢失 track + 已消失的人体持久名
        current_ids = {t.track_id for t in results}
        self._tracked = {tid: t for tid, t in self._tracked.items() if tid in current_ids}
        self._person_names = {tid: name for tid, name in self._person_names.items() if tid in current_ids}

        return results

    def draw_results(self, frame_bgr: np.ndarray, faces: list[TrackedFace]) -> np.ndarray:
        """绘制追踪框：人体框+人脸框叠加。仅含中文时才用 PIL，纯 ASCII 走快速 OpenCV 路径"""
        img = frame_bgr.copy()

        # 先收集所有标签，判断是否有中文
        label_ops = []  # [(x, y, text, color_bgr, font_size)]
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            if face.box_type == "person":
                matched = face.matched_ref is not None
                color = (0, 220, 100) if matched else (0, 165, 255)
                thickness = 3
                font_size = 16
            else:
                matched = face.matched_ref is not None
                color = (0, 255, 0) if matched else (100, 200, 255)
                thickness = 2
                font_size = 14

            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            text = face.label
            if text:
                label_ops.append((x1, y1, text, color, font_size))

        if not label_ops:
            return img

        # 快速路径：无中文直接用 OpenCV 画标签
        has_cjk = any(_has_non_ascii(t) for _, _, t, _, _ in label_ops)
        if not has_cjk:
            for x, y, text, color_bgr, _ in label_ops:
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                ly = y - th - 6
                if ly < 4:
                    ly = y + 4
                cv2.rectangle(img, (x, ly), (x + tw + 6, ly + th + 4), color_bgr, -1)
                cv2.putText(img, text, (x + 3, ly + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            return img

        # 慢速路径：含中文时用 PIL
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            draw = ImageDraw.Draw(pil_img)

            for x, y, text, color_bgr, fsize in label_ops:
                font = _get_font(fsize)
                bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                ly = y - th - 8
                if ly < 4:
                    ly = y + 4
                pad = 4
                pil_color = (color_bgr[2], color_bgr[1], color_bgr[0])
                draw.rectangle([x, ly, x + tw + pad * 2, ly + th + pad], fill=pil_color)
                draw.text((x + pad, ly), text, fill=(0, 0, 0), font=font)

            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as pil_err:
            logger.warning(f"PIL text render failed: {pil_err}, fallback OpenCV")
            for x, y, text, color_bgr, _ in label_ops:
                safe = text.encode("ascii", errors="replace").decode("ascii")
                (tw, th), _ = cv2.getTextSize(safe, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), color_bgr, -1)
                cv2.putText(img, safe, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        return img

    # ---------- 内部方法 ----------

    def _match_reference(self, embedding: np.ndarray) -> Optional[str]:
        """余弦相似度匹配参考库"""
        best_name = None
        best_sim = -1.0
        for name, ref_emb in self.reference_faces.items():
            sim = self._cosine_similarity(embedding, ref_emb)
            if sim > best_sim:
                best_sim = sim
                best_name = name
        if best_sim >= self.match_threshold:
            return best_name
        return None

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    @staticmethod
    def _iou(box_a, box_b) -> float:
        xa = max(box_a[0], box_b[0]); ya = max(box_a[1], box_b[1])
        xb = min(box_a[2], box_b[2]); yb = min(box_a[3], box_b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        return inter / (area_a + area_b - inter + 1e-8)

    def _assign_track(self, bbox: tuple, box_type: str = "face") -> int:
        """基于 IoU 的帧间 ID 分配（按 box_type 分开追踪）"""
        best_id, best_iou = None, 0.0
        for tid, tf in self._tracked.items():
            if getattr(tf, "box_type", "face") != box_type:
                continue
            iou_val = self._iou(bbox, tf.bbox)
            if iou_val > best_iou and iou_val > 0.3:
                best_iou, best_id = iou_val, tid
        if best_id is None:
            best_id = self._next_track_id
            self._next_track_id += 1
        self._tracked[best_id] = TrackedFace(
            track_id=best_id, bbox=bbox,
            label=f"{'Person' if box_type == 'person' else 'Face'}_{best_id}",
            box_type=box_type,
        )
        return best_id
