"""Entry point for a Hugging Face Space using the (free) Gradio SDK.

The Space runs `python space.py` and serves whatever listens on port 7860, so this
starts FlowTwin's FastAPI app directly; Gradio itself is not used.
"""

import os

import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")), proxy_headers=True, forwarded_allow_ips="*")
