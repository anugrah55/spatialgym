"""SpatialGym: an OpenEnv environment for agentic spatial reasoning."""

from .client import SpatialGymEnv
from .models import SpatialGymAction, SpatialGymObservation

__all__ = ["SpatialGymAction", "SpatialGymObservation", "SpatialGymEnv"]
