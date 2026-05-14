#!/usr/bin/env python
"""API服务启动脚本"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Fix OpenMP duplicate library issue on Windows + Anaconda
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import uvicorn

from mes_mold.api.server import MESApiServer
from mes_mold.config.settings import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="启动MES模型API服务")
    parser.add_argument("--config", default="configs/train.yaml", help="配置文件路径")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args()

    config = load_config(args.config)
    server = MESApiServer(config)

    logging.info("启动API服务: http://%s:%d", args.host, args.port)
    uvicorn.run(server.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
