"""MCP Server 启动器：无需设置 PYTHONPATH，供 mcp.json 直接引用。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jepa_ctx.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
