import carla
import py_trees
import numpy as np

from typing import Optional, List
from pydantic import BaseModel, Field

from ..atomic import AtomicBehavior, GameTime

from scenario_elements.config import Waypoint
from scenario_runner.ctn_operator import CtnSimOperator

class AIWalkerConfig(BaseModel):
    
    id: str = Field(..., description="Unique identifier of the NPC walker")
    model: str = Field(..., description="walker model name")
    rolename: str = Field(..., description="Role name, e.g., 'ego' or 'npc'")
    color: Optional[str] = Field(
        None, description="Walker color in format '(r,g,b)'"
    )
    category: Optional[str] = Field("pedestrian", description="walker category, e.g., 'walker'")
    trigger_time: float = Field(..., ge=0, description="Time to start moving (seconds)")
    route: List[Waypoint] = Field(
        ..., description="Behavior configuration for the walker"
    )
    bounding_box: Optional[dict] = Field(
        None, description="Bounding box dimensions and location offset"
    )
    
    def get_initial_waypoint(self) -> Waypoint:
        return self.route[0]
    
    def get_sink_location(self) -> carla.Location:
        if not self.route:
            raise ValueError("Route is empty, cannot get sink location")
        last_wp = self.route[-1]
        return carla.Location(x=last_wp.x, y=last_wp.y, z=last_wp.z)
    
    
EPSILON = 0.001

class AIWalkerBehavior(AtomicBehavior):
    """
    Behavior that creates a walker controlled by AI Walker controller.
    The walker go from source location to sink location.
    A parallel termination behavior has to be used.

    Important parameters:
    - source_location (carla.Location): Location at which the actor will be spawned
    - sink_location (carla.Location): Location at which the actor will be deleted
    """

    def __init__(
        self, 
        ctn_operator: CtnSimOperator, 
        actor: carla.Actor,
        config: AIWalkerConfig,
        name="AIWalkerBehavior"
    ):
        """
        Setup class members
        """
        super().__init__(name, actor=actor)

        self.ctn_operator = ctn_operator
        self._world = self.ctn_operator.get_world()

        # DIRECT control (not controller.ai.walker): the navmesh AI controller ignores our
        # start->goal line — it detours and only crosses at crosswalks. We instead drive the
        # walker straight along OUR route waypoints with WalkerControl, so the pedestrian
        # follows the authored trajectory exactly (can cross anywhere, in front of ego).
        self._route = list(config.route)
        self._idx = 1 if len(self._route) > 1 else 0
        self._sink_dist = 1.0
        self._walker = self._actor
        self._controller = None       # kept for terminate() compatibility
        # Ego-sync (hold until the real ego moves) is gated at the TREE level by the
        # WaitForHeroStart trigger — not here. An in-update hold reads as a standstill to
        # the sibling StandStill watchdog and gets the walker destroyed during warm-up.

    def _target(self):
        w = self._route[min(self._idx, len(self._route) - 1)]
        return carla.Location(x=w.x, y=w.y, z=w.z), max(0.1, getattr(w, "speed", 1.5) or 1.5)

    def initialise(self):
        """No AI controller — the walker is already spawned at route[0]; we drive it directly."""
        self._last_moving_time = GameTime.get_time()
        super().initialise()

    def update(self):
        """Drive the walker toward the next route waypoint with WalkerControl."""
        if self._walker is None or not self._walker.is_alive:
            return py_trees.common.Status.SUCCESS
        try:
            loc = self._walker.get_location()
        except RuntimeError:
            return py_trees.common.Status.SUCCESS
        if loc is None:
            return py_trees.common.Status.RUNNING

        tgt, spd = self._target()
        dx, dy = tgt.x - loc.x, tgt.y - loc.y
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < self._sink_dist:
            if self._idx >= len(self._route) - 1:
                try:
                    self._walker.apply_control(carla.WalkerControl(speed=0.0))
                except RuntimeError:
                    pass
                self.terminate(py_trees.common.Status.SUCCESS)
                return py_trees.common.Status.SUCCESS
            self._idx += 1
            tgt, spd = self._target()
            dx, dy = tgt.x - loc.x, tgt.y - loc.y
            dist = (dx * dx + dy * dy) ** 0.5 or 1.0
        try:
            self._walker.apply_control(carla.WalkerControl(
                direction=carla.Vector3D(dx / dist, dy / dist, 0.0), speed=float(spd), jump=False))
        except RuntimeError:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def _destroy_walker(self, walker, controller):
        if controller:
            try:
                controller.stop(); controller.destroy()
            except RuntimeError:
                pass

    def terminate(self, new_status):
        """
        Default terminate. Can be extended in derived class
        """
        try:
            self._destroy_walker(self._walker, self._controller)
        except RuntimeError:
            pass  # Actor was already destroyed