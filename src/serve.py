# -*- coding: utf-8 -*-
"""决策中心服务入口（开发测试环境 · CODING 模型仓库 src/serve.py 用）。

- 本地/测试机直接跑：        python3 serve.py        （默认 0.0.0.0:8000）
- 灵雀云/网关转发路径：      /v1/<服务名>/predict → 本服务 /api/abm/calculate
- 若在 py38_scipy conda 环境：先 source activate py38_scipy 再启动。

对外暴露的接口（决策中心/外部系统调用，与 src/api_server.py 一致）：
  GET  /                       决策中心前端页面
  POST /api/abm/calculate      传 targets + options，返回 task_id（异步）
  GET  /api/abm/progress/{id}  查进度
  GET  /api/abm/result/{id}    取结果（指标/摆布方案/流水线/评分明细）
  POST /api/abm/cancel/{id}    请求取消正在运行的任务
  GET  /api/abm/config_schema  取参数配置结构（决策中心前端用）
  GET  /api/abm/health         健康检查
"""
import os

import uvicorn
from api_server import app


def process():
    """CODING 模型仓库模板兼容：process 为入口函数。"""
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    process()
