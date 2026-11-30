"""FastAPI app for SpatialGym (HTTP + WebSocket endpoints from OpenEnv)."""

import os

from openenv.core.env_server.http_server import create_app

try:
    from ..models import SpatialGymAction, SpatialGymObservation
    from .spatialgym_environment import SpatialGymEnvironment
except ImportError:
    from models import SpatialGymAction, SpatialGymObservation
    from server.spatialgym_environment import SpatialGymEnvironment

app = create_app(
    SpatialGymEnvironment,
    SpatialGymAction,
    SpatialGymObservation,
    env_name="spatialgym",
    max_concurrent_envs=int(os.environ.get("SPATIALGYM_MAX_SESSIONS", "16")),
)


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    main(port=p.parse_args().port)
