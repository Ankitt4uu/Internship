def __getattr__(name):  # lazy imports so light modules (lane_classical) work without torch
    if name == "PerceptionStack":
        from .perception import PerceptionStack
        return PerceptionStack
    if name == "ClassicalLaneDetector":
        from .lane_classical import ClassicalLaneDetector
        return ClassicalLaneDetector
    raise AttributeError(name)
