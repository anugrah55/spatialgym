"""Hugging Face Space entry point (Gradio SDK, free CPU): the OpenEnv API plus the playground, on port 7860."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SPATIALGYM_PLAYGROUND", "1")
os.environ.setdefault("SPATIALGYM_MAX_SESSIONS", "4")  # cpu-basic: 2 vCPUs

if __name__ == "__main__":
    import uvicorn

    from server.app import app

    uvicorn.run(app, host="0.0.0.0", port=7860)
