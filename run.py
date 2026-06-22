"""
SceneMind 启动入口
用法:
    python run.py           # 启动服务 (默认 http://localhost:8765)
    python run.py --port 8080
"""
import sys
import os

# 修复 PyTorch + OpenCV/onnxruntime 共享 OpenMP 库冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 修复企业网络 SSL 证书问题 (GitHub 模型下载)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
# 禁用 urllib3 的 SSL 警告
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 把 backend 加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="SceneMind Face Tracker")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════╗
║      🎯 SceneMind Face Tracker         ║
║      人脸追踪服务启动中...               ║
║                                          ║
║  本机访问:                               ║
║  http://localhost:{args.port:<7}                ║
║  http://127.0.0.1:{args.port:<6}               ║""")

    # 显示局域网 IP
    import socket
    try:
        hostname = socket.gethostname()
        # 获取所有非回环 IPv4
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            sockaddr = info[4]
            ip: str = sockaddr[0]  # type: ignore[assignment]
            if not ip.startswith("127."):
                print(f"║                                          ║")
                print(f"║  局域网访问:                             ║")
                print(f"║  http://{ip}:{args.port:<6}               ║")
                break
    except Exception:
        pass

    print(f"""║                                          ║
║  按 Ctrl+C 停止服务                      ║
╚══════════════════════════════════════════╝""")

    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )
