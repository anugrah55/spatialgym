"""SpatialGym client (persistent WebSocket session to a SpatialGym server)."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import SpatialGymAction, SpatialGymObservation


class SpatialGymEnv(EnvClient[SpatialGymAction, SpatialGymObservation, State]):
    """
    >>> with SpatialGymEnv(base_url="https://<user>-spatialgym.hf.space").sync() as env:
    ...     r = env.reset(seed=0, level=1, family="distance")
    ...     r = env.step(SpatialGymAction(code="answer(2.0)"))
    ...     r.reward, r.observation.info["ground_truth"]
    """

    def _step_payload(self, action: SpatialGymAction) -> Dict:
        return {"code": action.code}

    def _parse_result(self, payload: Dict) -> StepResult[SpatialGymObservation]:
        o = payload.get("observation", {})
        obs = SpatialGymObservation(text=o.get("text", ""), images=o.get("images", []), info=o.get("info", {}),
                                    done=payload.get("done", False), reward=payload.get("reward"),
                                    metadata=o.get("metadata", {}))
        return StepResult(observation=obs, reward=payload.get("reward"), done=payload.get("done", False))

    def _parse_state(self, payload: Dict) -> State:
        return State(**payload)
