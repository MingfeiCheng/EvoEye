import time
import math
import copy
import carla
import py_trees
import operator

from typing import List, Optional
from pydantic import BaseModel, Field
from loguru import logger

from ..atomic import AtomicBehavior, GameTime
from .agent import BehaviorWaypointAgent, get_basic_config
from scenario_elements.config import Waypoint

class WaypointVehicleConfig(BaseModel):

    id: str = Field(..., description="Unique identifier of the NPC vehicle")
    model: str = Field(..., description="Vehicle model name")
    rolename: str = Field(..., description="Role name, e.g., 'ego' or 'npc'")
    color: Optional[str] = Field(
        None, description="Vehicle color in format '(r,g,b)'"
    )
    category: Optional[str] = Field("car", description="Vehicle category, e.g., 'car'")
    trigger_time: float = Field(..., ge=0, description="Time to start moving (seconds)")
    route: List[Waypoint] = Field(
        ..., description="List of waypoints describing the route"
    )
    bounding_box: Optional[dict] = Field(
        None, description="Bounding box dimensions and location offset"
    )
    ignore_traffic_lights: bool = Field(
        False, description="If True, the vehicle ignores red traffic lights"
    )
    reactive_merge: Optional[dict] = Field(
        None, description="Runtime-reactive cut-in: {side:'left'|'right', trigger_dist:m, "
                          "lc_len:m, cruise_speed:m/s}. The NPC cruises in its adjacent lane "
                          "and merges toward the ego lane when the REAL ego is within "
                          "trigger_dist longitudinally (robust to the ego's actual speed, "
                          "unlike an offline-baked merge point).")

    def get_initial_waypoint(self) -> Waypoint:
        return self.route[0]

EPSILON = 0.001

class WaypointVehicleBehavior(AtomicBehavior):
    """
    Behavior for NPC vehicles in the scenario.
    This class extends AtomicBehavior to define specific behaviors for NPC vehicles.
    """

    def __init__(
        self, 
        actor: carla.Actor,
        actor_config: WaypointVehicleConfig,
        stuck_timeout: float = 30.0,
        name: str = "WaypointVehicleBehavior"
    ):
        """
        Initialize the WaypointVehicleBehavior with a given NPCVehicle instance.

        :param vehicle: An instance of NPCVehicle that this behavior will control.
        """
        super().__init__(name, actor)
        
        self._actor_config = actor_config
        self._route = self._actor_config.route
        
        self._local_planner = None
        self._unique_id = 0
        
        self._stuck_timeout = stuck_timeout
        self._last_moving_time = 0.0
        # runtime-reactive cut-in state
        self._reactive_merge = self._actor_config.reactive_merge
        self._merged = False
        self._hero = None
        # Ego-sync (hold until the real ego moves) is done at the TREE level by the
        # WaitForHeroStart trigger gating this behavior's sub-tree — NOT here. An in-update
        # hold would be read as a standstill by the sibling StandStill watchdog and get the
        # NPC destroyed during Apollo's warm-up, so this behavior just drives once it starts.

    def initialise(self):
        super().initialise()
        self._unique_id = int(round(time.time() * 1e9))
        try:
            # running_WF_actor_ -> update for terminate
            # check whether WF for this actor is already running and add new WF to running_WF list
            check_attr = operator.attrgetter("running_WF_actor_{}".format(self._actor.id))
            running = check_attr(py_trees.blackboard.Blackboard())
            active_wf = copy.copy(running)
            active_wf.append(self._unique_id)
            py_trees.blackboard.Blackboard().set("running_WF_actor_{}".format(self._actor.id), active_wf, overwrite=True)
        except AttributeError:
            # no WF is active for this actor
            py_trees.blackboard.Blackboard().set("terminate_WF_actor_{}".format(self._actor.id), [], overwrite=True)
            py_trees.blackboard.Blackboard().set("running_WF_actor_{}".format(self._actor.id), [self._unique_id], overwrite=True)

        if self._actor is None or not self._actor.is_alive:
            return False

        self._apply_local_planner(self._actor)

        self._last_moving_time = GameTime.get_time()
        return True

    def _apply_local_planner(self, actor: carla.Actor):
        opt = get_basic_config()
        opt["ignore_traffic_lights"] = self._actor_config.ignore_traffic_lights
        # Scripted NPCs follow their waypoint route + speeds deterministically (no reactive
        # car-following/avoidance) — otherwise they brake for each other and the ego (走走停停) and
        # the scripted cut-in does not execute as designed. The ADS-under-test is what reacts.
        opt["ignore_vehicles"] = True
        local_planner = BehaviorWaypointAgent(
            actor,
            opt_dict=opt,
            behavior='normal'
        )
        local_planner.set_global_plan(self._route, stop_waypoint_creation=False)
        self._local_planner = local_planner

    def _maybe_reactive_merge(self):
        """Cut-in that merges relative to the REAL ego: while in its adjacent lane, watch the
        hero's longitudinal position; once the ego is from `trigger_dist` behind up to ~alongside,
        swap the route to a lane-change into the ego lane (a natural, close cut-in regardless of
        the ego's actual speed). Fires once."""
        if not self._reactive_merge or self._merged or self._actor is None or not self._actor.is_alive:
            return
        world = self._actor.get_world()
        if self._hero is None or not self._hero.is_alive:
            self._hero = next((a for a in world.get_actors().filter("vehicle.*")
                               if a.attributes.get("role_name") == "hero"), None)
        if self._hero is None:
            return
        tf = self._actor.get_transform()
        fwd = tf.get_forward_vector()
        hl, nl = self._hero.get_location(), tf.location
        rel_lon = (hl.x - nl.x) * fwd.x + (hl.y - nl.y) * fwd.y   # <0: ego behind the cut-in
        td = max(float(self._reactive_merge.get("trigger_dist", 14.0)), 11.0)
        # Merge while the cut-in is a COMFORTABLE distance in front of the ego (FRONT_MIN..td ahead),
        # not 2-3m (too aggressive/unnatural) and not alongside (sideswipe). A real cut-in merges
        # ~1-2 car-lengths ahead with a gradual lane change (lc_len); the ego then closes on it.
        FRONT_MIN = 9.0
        if not (-td <= rel_lon <= -FRONT_MIN):
            return
        plan = self._build_merge_plan(world.get_map())
        if plan:
            self._local_planner.set_global_plan(plan, stop_waypoint_creation=False, clean_queue=True)
            self._merged = True
            logger.info("[reactive cut-in {}] merging into ego lane (rel_lon={:.1f}m, side={})",
                        self._actor.id, rel_lon, self._reactive_merge.get("side"))

    def _build_merge_plan(self, cmap):
        """Lane-change plan from the cut-in's CURRENT pose into the EGO's actual lane (robust — no
        reliance on CARLA's left/right convention). Uses on-lane waypoints (set_global_plan uses
        project_to_road=False). The merge fires when the ego is ~alongside, so the ego's lane just
        ahead = right in front of the ego = a natural, close cut-in."""
        rm = self._reactive_merge
        cur = cmap.get_waypoint(self._actor.get_location(), lane_type=carla.LaneType.Driving)
        ego_wp = cmap.get_waypoint(self._hero.get_location(), lane_type=carla.LaneType.Driving)
        if cur is None or ego_wp is None:
            return None
        spd = float(rm.get("cruise_speed", 6.0))
        lc_len = max(float(rm.get("lc_len", 8.0)), 4.0)
        ro = "CHANGELANELEFT" if rm["side"] == "left" else "CHANGELANERIGHT"

        def W(wp, r="LANEFOLLOW"):
            t = wp.transform
            return {"x": t.location.x, "y": t.location.y, "z": t.location.z + 0.3,
                    "yaw": t.rotation.yaw, "speed": spd, "road_option": r}

        plan = [W(cur)]                       # idx 0 is skipped by set_global_plan
        nxt = cur.next(2.0)
        if nxt:
            plan.append(W(nxt[0]))            # a touch ahead in the current lane (smooth start)
        base = ego_wp.next(lc_len)            # cross into the EGO lane, ~lc_len ahead of the ego
        w = base[0] if base else ego_wp
        plan.append(W(w, ro))
        for d in (4.0, 8.0, 14.0, 22.0, 32.0, 45.0, 60.0):   # then continue in the ego lane
            nl = w.next(d)
            if nl:
                plan.append(W(nl[0]))
        return plan if len(plan) >= 3 else None

    def update(self):
        """
        Compute next control step for the given waypoint plan, obtain and apply control to actor
        """
        if self._actor is None or not self._actor.is_alive or self._local_planner is None:
            return py_trees.common.Status.SUCCESS
        
        new_status = py_trees.common.Status.RUNNING

        # self._global_tracker.update_agent(self._actor)

        # check thread conflicts.
        check_term = operator.attrgetter("terminate_WF_actor_{}".format(self._actor.id))
        terminate_wf = check_term(py_trees.blackboard.Blackboard())
        check_run = operator.attrgetter("running_WF_actor_{}".format(self._actor.id))
        active_wf = check_run(py_trees.blackboard.Blackboard())
        # Termination of WF if the WFs unique_id is listed in terminate_wf
        # only one WF should be active, therefore all previous WF have to be terminated
        # this is to make sure that new added agent overwrite previous ones, so, skip this
        if self._unique_id in terminate_wf:
            terminate_wf.remove(self._unique_id)
            if self._unique_id in active_wf:
                active_wf.remove(self._unique_id)
            py_trees.blackboard.Blackboard().set("terminate_WF_actor_{}".format(self._actor.id), terminate_wf, overwrite=True)
            py_trees.blackboard.Blackboard().set("running_WF_actor_{}".format(self._actor.id), active_wf, overwrite=True)
            new_status = py_trees.common.Status.SUCCESS
            return new_status

        # runtime-reactive cut-in: merge toward the ego lane when the REAL ego is close
        self._maybe_reactive_merge()

        # start update action - replace by localplanner output
        success = True
        if self._actor is not None and self._actor.is_alive and self._local_planner is not None:
            control = self._local_planner.run_step(debug=False)
            # logger.debug("actor {} status {}", self._actor.id, control)
            self._actor.apply_control(control)
            # Check if the actor reached the end of the plan
            #  replace access to private _waypoints_queue with public getter
            if not self._local_planner.is_task_finished():  # pylint: disable=protected-access
                success = False
            

        current_velocity = self._actor.get_velocity()
        current_speed = math.sqrt(current_velocity.x ** 2 + current_velocity.y ** 2 + current_velocity.z ** 2) 
        if success:
            if current_speed < 0.01:
                new_status = py_trees.common.Status.SUCCESS
                
        # check stuck time -> remove actor if stuck for too long
        if current_speed > EPSILON:
            self._last_moving_time = GameTime.get_time()
        else:
            if GameTime.get_time() - self._last_moving_time > self._stuck_timeout:
                new_status = py_trees.common.Status.SUCCESS
                
        return new_status

    def terminate(self, new_status):
        """
        On termination of this behavior,
        the controls should be set back to 0.
        """
        if self._actor is not None and self._actor.is_alive:
            control = self._actor.get_control()
            control.throttle = 0
            control.steering = 0
            control.brake = 1.0
            self._actor.apply_control(control)

        super().terminate(new_status)