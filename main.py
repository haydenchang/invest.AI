"""Backend entrypoint. Run with: python main.py"""
from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    # reload=True triggers multiprocessing on Windows, causing PermissionError [WinError 5]
    # on CreateNamedPipe. Use reload=False; for dev, run: uvicorn app:app --reload
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
