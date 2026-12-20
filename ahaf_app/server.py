"""AHAF test bench, local server: a thin FastAPI wrapper around core.py.

    python3 server.py            # http://127.0.0.1:8765
"""
import sys

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

import core

app = FastAPI(title="AHAF test bench")


@app.api_route("/api/{rest:path}", methods=["GET", "POST"])
async def api(rest: str, request: Request):
    from starlette.concurrency import run_in_threadpool
    raw = (await request.body()).decode() if request.method == "POST" else ""
    path = "/api/" + rest

    def call():
        fn = core.ROUTES.get(path)
        if fn is None:
            return 404, {"detail": f"unknown route {path}"}
        try:
            return 200, fn(__import__("json").loads(raw) if raw else {})
        except core.ApiError as e:
            return e.status, {"detail": e.detail}
    status, body = await run_in_threadpool(call)
    return JSONResponse(body, status_code=status)


@app.get("/")
def index():
    return FileResponse(core.ROOT / "static" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/worker.js")
def worker():
    return FileResponse(core.ROOT / "static" / "worker.js")


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
