"""Point-LIO: LiDAR-Inertial Odometry with point-by-point updates.

This module implements Point-LIO for the Unitree L2 LiDAR using:
- MLX for GPU-accelerated matrix operations on Apple Silicon
- LiKD-tree for incremental k-NN map queries
- Error-State Kalman Filter (ESKF) in output mode

Key modules:
- lio.math: Quaternion/SO3 operations (MLX-accelerated)
- lio.state: State and covariance definitions
- lio.eskf: Error-State Kalman Filter
- lio.map: LiKD-tree map management
- lio.node: Tinman async node for LIO pipeline
"""

from .eskf import ESKF
from .map import LioMap
from .node import LioProcessor, lio_debug_node, lio_node
from .state import LioCovariance, LioState

__all__ = [
    "LioState",
    "LioCovariance",
    "ESKF",
    "LioMap",
    "LioProcessor",
    "lio_node",
    "lio_debug_node",
]
