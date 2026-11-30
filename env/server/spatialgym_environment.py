"""OpenEnv adapter around :class:`spatialgym.SpatialGymCore`."""

from typing import Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import SpatialGymAction, SpatialGymObservation
    from ..spatialgym import SpatialGymCore
except ImportError:
    from models import SpatialGymAction, SpatialGymObservation
    from spatialgym import SpatialGymCore


class SpatialGymEnvironment(Environment):
    """Agentic spatial reasoning over procedurally generated 3D scenes.

    reset(seed=None, level=1, family=None, tools=None)
        level  0-3   curriculum (objects, occluding walls, tool noise, answer margins)
        family       distance | direction_pair | closest | count | rotation | taller_pair
        tools        oracle | noisy | none
    step(SpatialGymAction(code=...))  runs one cell; reward arrives when answer(...) is called.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True  # each instance owns its own kernel process

    def __init__(self):
        self.core = SpatialGymCore()
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, level: int = 1,
              family: Optional[str] = None, tools: Optional[str] = None) -> SpatialGymObservation:
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        o = self.core.reset(seed=seed, level=level, family=family, tools=tools)
        self._state.seed = o["info"]["seed"]
        self._state.level = level
        self._state.family = o["info"]["family"]
        return SpatialGymObservation(text=o["text"], images=o["images"], info=o["info"], done=False, reward=0.0)

    def step(self, action: SpatialGymAction) -> SpatialGymObservation:  # type: ignore[override]
        self._state.step_count += 1
        o = self.core.step(action.code)
        return SpatialGymObservation(text=o["text"], images=o["images"], info=o["info"],
                                     done=o["done"], reward=o["reward"])

    @property
    def state(self) -> State:
        return self._state

    def close(self):
        self.core.close()
