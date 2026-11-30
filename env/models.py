"""Action / observation types for SpatialGym (OpenEnv)."""

from typing import Any, Dict, List

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class SpatialGymAction(Action):
    """One Python cell to run in the episode's persistent kernel."""

    code: str = Field(..., description="Python code to execute; call answer(...) to finish")


class SpatialGymObservation(Observation):
    """Kernel feedback (stdout, errors, budget) plus any images (base64 PNG)."""

    text: str = Field(default="", description="Task prompt on reset; kernel feedback on step")
    images: List[str] = Field(default_factory=list, description="Base64-encoded PNG images")
    info: Dict[str, Any] = Field(default_factory=dict, description="Episode info; ground truth only once done")
