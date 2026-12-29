import os
import uvicorn

if __name__ == "__main__":
    uvicorn.run("studio.server:app", host=os.getenv("HOST","127.0.0.1"),
                port=int(os.getenv("PORT","8765")), access_log=False,
                proxy_headers=False, timeout_keep_alive=10, limit_concurrency=100)
