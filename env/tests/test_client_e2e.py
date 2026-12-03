"""End-to-end: start the OpenEnv server, then play episodes through the OpenEnv client over the network.

    cd env && .venv/bin/python tests/test_client_e2e.py
    SPATIALGYM_URL=http://127.0.0.1:8000 .venv/bin/python tests/test_client_e2e.py   # against a running container
"""

import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))  # so `env` imports as a package


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    from env.client import SpatialGymEnv
    from env.models import SpatialGymAction

    url = os.environ.get("SPATIALGYM_URL")  # test an already running server (e.g. the Docker image) instead
    srv = None
    if not url:
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(port)], cwd=HERE,
                               env={**os.environ, "SPATIALGYM_PLAYGROUND": "0"},
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    host, port = url.split("//")[1].split(":")
    try:
        for _ in range(60):
            try:
                socket.create_connection((host, int(port)), timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        with SpatialGymEnv(base_url=url).sync() as env:
            for fam in ["count", "closest", "distance"]:
                r = env.reset(seed=123, level=1, family=fam)
                obs = r.observation
                assert obs.images and "TASK:" in obs.text, "reset must return views and the task"
                # one exploratory cell, then a deliberately simple answer
                r = env.step(SpatialGymAction(code="print(len(views)); i = look(90); print(i)"))
                if not (not r.done and r.observation.images):
                    print("DEBUG done", r.done, "n_images", len(r.observation.images or []), "text:", r.observation.text[:600])
                assert not r.done and r.observation.images, "look() must return a new rendered view"
                guess = {"count": "answer([1, 1])", "closest": "answer('wall 1')", "distance": "answer([1.0, 1.0])"}[fam]
                r = env.step(SpatialGymAction(code=guess))
                print(f"{fam:9s} done={r.done} reward={r.reward:+.3f} info={ {k: r.observation.info.get(k) for k in ('score', 'looks')} }")
                assert r.done, "answer() must end the episode"
        print("E2E OK: reset / step / look / answer over the OpenEnv client")
    finally:
        if srv:
            srv.terminate()
            srv.wait(timeout=10)


if __name__ == "__main__":
    main()
