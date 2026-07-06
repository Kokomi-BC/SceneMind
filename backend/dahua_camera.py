"""
大华摄像头管理 — 使用官方 NetSDK 拉流（可靠替代 RTSP+FFMPEG）
通过 PlaySDK 解码 → 回调拿到 YUV420 → 转为 BGR OpenCV 帧
"""
import ctypes
import logging
import threading
import time
import traceback

import numpy as np
import cv2

from ctypes import c_byte, c_ubyte, c_int, c_void_p, POINTER, sizeof, cast, byref
from NetSDK.NetSDK import NetClient
from NetSDK.SDK_Callback import fDisConnect, fHaveReConnect, fDecCBFun, fRealDataCallBackEx2
from NetSDK.SDK_Enum import SDK_RealPlayType, EM_LOGIN_SPAC_CAP_TYPE, EM_REALDATA_FLAG
from NetSDK.SDK_Struct import (
    C_LLONG, NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY,
    NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY, PLAY_FRAME_INFO,
)

logger = logging.getLogger("DahuaCamera")


class DahuaCamera:
    """单个大华摄像头的连接管理 — 官方 SDK 拉流 + YUV→BGR 转换"""

    def __init__(self, ip: str, port: int, username: str, password: str, channel: int = 1, subtype: int = 0):
        self.ip = ip
        self.port = port
        self.username = username
        self.password = password
        self.channel = channel
        self.subtype = subtype

        self.sdk = NetClient()
        self._login_id = C_LLONG(0)
        self._play_id = C_LLONG(0)
        self._free_port = c_int(0)
        self._initialized = False

        # 回调
        self._disconnect_cb = fDisConnect(self._on_disconnect)
        self._reconnect_cb = fHaveReConnect(self._on_reconnect)
        self._realdata_cb = fRealDataCallBackEx2(self._on_real_data)
        self._decode_cb = fDecCBFun(self._on_decode_frame)

        # 帧缓冲
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = False

    # ---------- 连接管理 ----------

    def connect(self) -> bool:
        """登录 + 启动拉流 + 解码"""
        try:
            # 初始化 SDK
            if not self._initialized:
                self.sdk.InitEx(self._disconnect_cb)
                self.sdk.SetAutoReconnect(self._reconnect_cb)
                self._initialized = True

            # 登录（优先标准登录，部分设备不支持高安全登录）
            logger.info(f"  尝试登录 {self.ip}:{self.port} ...")
            self._login_id, _, error_msg = self.sdk.LoginEx2(
                self.ip, self.port, self.username, self.password
            )
            login_val = self._login_id.value if hasattr(self._login_id, 'value') else int(self._login_id)
            if login_val == 0:
                # 回退：尝试高安全登录
                logger.info(f"  标准登录失败({error_msg})，尝试高安全登录...")
                stu_in = NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY()
                stu_in.dwSize = sizeof(NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY)
                stu_in.szIP = self.ip.encode()
                stu_in.nPort = self.port
                stu_in.szUserName = self.username.encode()
                stu_in.szPassword = self.password.encode()
                stu_in.emSpecCap = EM_LOGIN_SPAC_CAP_TYPE.TCP
                stu_in.pCapParam = None
                stu_out = NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY()
                stu_out.dwSize = sizeof(NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY)
                self._login_id, _, error_msg = self.sdk.LoginWithHighLevelSecurity(stu_in, stu_out)
                login_val = self._login_id.value if hasattr(self._login_id, 'value') else int(self._login_id)
                if login_val == 0:
                    logger.error(f"大华登录失败 ({self.ip}:{self.port}): {error_msg}")
                    return False
            logger.info(f"✓ 大华登录成功: {self.ip}:{self.port}  (ID={login_val})")

            # 获取 PlaySDK 空闲端口
            result, self._free_port = self.sdk.GetFreePort()
            if not result:
                logger.error(f"获取 PlaySDK 端口失败: {self.sdk.GetLastErrorMessage()}")
                return False
            logger.info(f"  PlaySDK 端口: {self._free_port}")

            self.sdk.OpenStream(self._free_port)
            self.sdk.Play(self._free_port, 0)  # hwnd=0 不显示窗口

            # 开始拉流 (通道是 0-indexed)
            stream_type = SDK_RealPlayType.Realplay if self.subtype == 0 else SDK_RealPlayType.Realplay_1
            logger.info(f"  开始拉流 ch={self.channel} subtype={self.subtype} stream_type={stream_type}")
            self._play_id = self.sdk.RealPlayEx(self._login_id, self.channel, 0, stream_type)
            play_val = self._play_id.value if hasattr(self._play_id, 'value') else self._play_id
            if play_val == 0:
                err = self.sdk.GetLastErrorMessage()
                logger.error(f"拉流失败: {err}")
                return False

            # 设置回调：原始数据 → 喂给 PlaySDK 解码
            self.sdk.SetRealDataCallBackEx2(
                self._play_id, self._realdata_cb, None, EM_REALDATA_FLAG.RAW_DATA
            )
            # 设置解码回调：拿到 YUV 帧
            self.sdk.SetDecCallBack(self._free_port, self._decode_cb)

            self._running = True
            logger.info(f"✓ 大华拉流成功 (ch={self.channel}, subtype={self.subtype})")
            return True

        except Exception as e:
            logger.error(f"大华连接异常: {e}")
            traceback.print_exc()
            self.disconnect()
            return False

    def disconnect(self):
        """断开连接，释放资源"""
        self._running = False
        try:
            pid = self._play_id.value if hasattr(self._play_id, 'value') else int(self._play_id)
            if pid:
                self.sdk.StopRealPlayEx(self._play_id)
                self._play_id = C_LLONG(0)
        except Exception:
            pass
        try:
            fport = self._free_port.value if hasattr(self._free_port, 'value') else int(self._free_port)
            if fport:
                self.sdk.SetDecCallBack(self._free_port, None)
                self.sdk.Stop(self._free_port)
                self.sdk.CloseStream(self._free_port)
                self.sdk.ReleasePort(self._free_port)
                self._free_port = c_int(0)
        except Exception:
            pass
        try:
            lid = self._login_id.value if hasattr(self._login_id, 'value') else int(self._login_id)
            if lid:
                self.sdk.Logout(self._login_id)
                self._login_id = C_LLONG(0)
        except Exception:
            pass
        with self._frame_lock:
            self._latest_frame = None

    def cleanup(self):
        """完全清理 SDK"""
        self.disconnect()
        try:
            if self._initialized:
                self.sdk.Cleanup()
                self._initialized = False
        except Exception:
            pass

    # ---------- 帧读取 ----------

    def read_frame(self) -> np.ndarray | None:
        """获取最新解码帧（BGR 格式，供 OpenCV 使用）"""
        with self._frame_lock:
            frame = self._latest_frame
        return frame.copy() if frame is not None else None

    # ---------- 回调（在 C 线程中执行）----------

    def _on_disconnect(self, lLoginID, pchDVRIP, nDVRPort, dwUser):
        logger.warning(f"大华断线: {self.ip}")

    def _on_reconnect(self, lLoginID, pchDVRIP, nDVRPort, dwUser):
        logger.info(f"大华重连: {self.ip}")

    def _on_real_data(self, lRealHandle, dwDataType, pBuffer, dwBufSize, param, dwUser):
        """收到原始流数据 → 喂给 PlaySDK 解码"""
        if lRealHandle == self._play_id and self._running:
            try:
                self.sdk.InputData(self._free_port, pBuffer, dwBufSize)
            except Exception:
                pass

    def _on_decode_frame(self, nPort, pBuf, nSize, pFrameInfo, pUserData, nReserved2):
        """PlaySDK 解码出 YUV 帧 → 转为 BGR numpy 数组"""
        if not self._running:
            return
        try:
            info: PLAY_FRAME_INFO = pFrameInfo.contents
            if info.nType != 3:  # 3 = 视频帧 (T_VIDEO)
                return

            width = info.nWidth
            height = info.nHeight
            if width <= 0 or height <= 0 or nSize <= 0:
                return

            # 读取 YUV420 (IYUV) 数据 → 直接 reshape + cvtColor
            yuv_data = cast(pBuf, POINTER(c_ubyte * nSize)).contents
            yuv = np.ctypeslib.as_array(yuv_data).reshape((height + height // 2, width)).astype(np.uint8)
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

            with self._frame_lock:
                self._latest_frame = bgr

        except Exception as e:
            logger.debug(f"YUV 转换错误: {e}")


# ---------- 多摄像头管理器 ----------

class DahuaCameraManager:
    """管理多个大华摄像头连接 — 与现有 IpCameraManager 接口兼容"""

    def __init__(self):
        self._cameras: dict[str, dict] = {}
        self._connections: dict[str, DahuaCamera] = {}
        self._refcount: dict[str, int] = {}
        self._lock = threading.RLock()  # 可重入锁（unregister 中调 disconnect 需要）

    def register(self, name: str, ip: str, port: int,
                 username: str, password: str,
                 channel: int = 1, subtype: int = 0) -> str:
        """注册一个大华摄像头，返回 camera_id。已存在相同设备则返回已有 ID"""
        import uuid
        with self._lock:
            # 去重：相同 IP+端口+通道 不重复注册
            for cid, info in self._cameras.items():
                if (info["ip"] == ip and info["port"] == port
                        and info.get("channel", 1) == channel):
                    logger.info(f"大华摄像头已存在: {name} → {cid}")
                    return cid

            cam_id = str(uuid.uuid4())[:8]
            self._cameras[cam_id] = {
                "name": name, "ip": ip, "port": port,
                "username": username, "password": password,
                "channel": channel, "subtype": subtype,
            }
        logger.info(f"✓ 已注册大华摄像头: {name} ({ip}:{port})")
        return cam_id

    def unregister(self, cam_id: str) -> bool:
        with self._lock:
            if cam_id not in self._cameras:
                return False
            self.disconnect(cam_id)
            del self._cameras[cam_id]
        return True

    def list_cameras(self) -> list[dict]:
        with self._lock:
            return [
                {"id": cid, "name": info["name"],
                 "ip": info["ip"], "port": info["port"]}
                for cid, info in self._cameras.items()
            ]

    def connect(self, cam_id: str) -> bool:
        """连接指定摄像头（引用计数）"""
        with self._lock:
            if cam_id not in self._cameras:
                return False
            if cam_id in self._connections:
                self._refcount[cam_id] = self._refcount.get(cam_id, 0) + 1
                return True

            info = self._cameras[cam_id]
            cam = DahuaCamera(
                ip=info["ip"], port=info["port"],
                username=info["username"], password=info["password"],
                channel=info.get("channel", 1), subtype=info.get("subtype", 0),
            )
            if cam.connect():
                self._connections[cam_id] = cam
                self._refcount[cam_id] = 1
                return True
            return False

    def disconnect(self, cam_id: str):
        with self._lock:
            self._refcount[cam_id] = max(0, self._refcount.get(cam_id, 1) - 1)
            if self._refcount.get(cam_id, 0) <= 0:
                conn = self._connections.pop(cam_id, None)
                self._refcount.pop(cam_id, None)
                if conn:
                    try:
                        conn.cleanup()
                    except Exception as e:
                        logger.warning(f"大华摄像头清理异常: {e}")

    def read_frame(self, cam_id: str) -> np.ndarray | None:
        with self._lock:
            conn = self._connections.get(cam_id)
        if conn:
            return conn.read_frame()
        return None

    def is_connected(self, cam_id: str) -> bool:
        with self._lock:
            conn = self._connections.get(cam_id)
        return conn is not None and conn._running

    def shutdown(self):
        """清理所有连接"""
        with self._lock:
            for cam_id in list(self._connections.keys()):
                self._connections[cam_id].cleanup()
            self._connections.clear()
            self._refcount.clear()
