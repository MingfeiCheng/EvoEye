# Copyright (c) # Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.


""" This module implements an agent that roams around a track following random
waypoints and avoiding other vehicles. The agent also responds to traffic lights,
traffic signs, and has different possible configurations. """

import numpy as np
import carla
from loguru import logger

from .navigation.local_planner import RoadOption
from .navigation.behavior_types import Cautious, Aggressive, Normal
from .navigation.misc import get_speed, positive, is_within_distance, compute_distance
from .basic_agent import BasicAgent, STATIC_LIST

# Clear-path speed cap (km/h) for scripted NPCs: once an NPC runs past its finite scripted
# route the local planner auto-extends the path at the road's posted limit (~90 km/h here),
# which makes NPCs zoom away unnaturally on this ~30 km/h ego road. Cap the clear-path speed
# just above the max scripted NPC speed (15 m/s = 54 km/h) so scripted speeds pass through
# unchanged but the auto-extended tail stays natural. The per-waypoint scripted speed still
# caps below this via local_planner.run_step's min(assigned_speed, target_speed).
_SCRIPTED_CLEAR_CAP = 58.0

def get_basic_config():
    return {
        "base_vehicle_threshold": 10.0,
        "base_tlight_threshold": 5.0,
        "sampling_resolution": 2.0,
        "ignore_traffic_lights": False,
        "ignore_stop_signs": False,
        "ignore_vehicles": False,
        # controller
        "dt": 1.0/20.0,
        "sampling_radius": 2.0,
        "lateral_control_dict": {
            'K_P': 1.2,
            'K_D': 0.05,
            'K_I': 0.01,
        },
        "longitudinal_control_dict": {
            'K_P': 1.0,
            'K_D': 0.05,
            'K_I': 0.0,
        },
        "max_throttle": 0.8,
        "max_brake": 1.0,
        "max_steering": 0.8,
        "offset": 0.1,
        "base_min_distance": 3.0,
        "follow_speed_limits": False
    }

class BehaviorWaypointAgent(BasicAgent):
    """
    BehaviorAgent navigates scenes following waypoints, respecting traffic lights,
    avoiding vehicles and pedestrians, with configurable driving behavior profiles.
    """

    def __init__(self, vehicle, opt_dict, behavior='normal'):
        super().__init__(vehicle, opt_dict=opt_dict)
        self._look_ahead_steps = 0

        # Vehicle information
        self._speed = 0
        self._speed_limit = 0
        self._direction = None
        self._incoming_direction = None
        self._incoming_waypoint = None
        self._min_speed = 5
        self._behavior = None
        self._sampling_resolution = 4.5

        # Cached actor lists — refreshed each step to avoid per-query overhead
        self._cached_lights = None
        self._cached_vehicles = None
        self._cached_walkers = None
        self._cached_statics = None

        # Parameters for agent behavior
        if behavior == 'cautious':
            self._behavior = Cautious()
        elif behavior == 'normal':
            self._behavior = Normal()
        elif behavior == 'aggressive':
            self._behavior = Aggressive()

    def _refresh_actor_cache(self):
        """Fetch all actors once per tick and cache filtered lists."""
        actor_list = self._world.get_actors()
        self._cached_lights = actor_list.filter("*traffic_light*")
        self._cached_vehicles = actor_list.filter("*vehicle*")
        self._cached_walkers = actor_list.filter("*walker.pedestrian*")
        # Cache static obstacles
        self._cached_statics = []
        for static_name in STATIC_LIST:
            self._cached_statics.extend(actor_list.filter(f"*{static_name}*"))

    def _update_information(self):
        """
        Updates ego vehicle state and refreshes cached actor lists.
        """
        self._refresh_actor_cache()

        self._speed = get_speed(self._vehicle)
        self._speed_limit = self._vehicle.get_speed_limit()
        self._local_planner.set_speed(self._speed_limit)
        self._direction = self._local_planner.target_road_option
        if self._direction is None:
            self._direction = RoadOption.LANEFOLLOW

        self._look_ahead_steps = int((self._speed_limit) / 10)

        self._incoming_waypoint, self._incoming_direction, _ = self._local_planner.get_incoming_waypoint_and_direction(
            steps=self._look_ahead_steps)
        if self._incoming_direction is None:
            self._incoming_direction = RoadOption.LANEFOLLOW

    def _vehicle_obstacle_detected(self, vehicle_list, proximity_th, up_angle_th, low_angle_th=0, lane_offset=0):
        """
        Check if a given vehicle is an obstacle in our way. To this end we take
        into account the road and lane the target vehicle is on and run a
        geometry test to check if the target vehicle is under a certain distance
        in front of our ego vehicle. We also check the next waypoint, just to be
        sure there's not a sudden road id change.

        WARNING: This method is an approximation that could fail for very large
        vehicles, which center is actually on a different lane but their
        extension falls within the ego vehicle lane. Also, make sure to remove
        the ego vehicle from the list. Lane offset is set to +1 for right lanes
        and -1 for left lanes, but this has to be inverted if lane values are
        negative.

            :param vehicle_list: list of potential obstacle to check
            :param proximity_th: threshold for the agent to be alerted of
            a possible collision
            :param up_angle_th: upper threshold for angle
            :param low_angle_th: lower threshold for angle
            :param lane_offset: for right and left lane changes
            :return: a tuple given by (bool_flag, vehicle, distance), where:
            - bool_flag is True if there is a vehicle ahead blocking us
                   and False otherwise
            - vehicle is the blocker object itself
            - distance is the meters separating the two vehicles
        """
        ego_transform = self._vehicle.get_transform()
        ego_location = ego_transform.location
        ego_wpt = self._map.get_waypoint(ego_location)

        # Get the right offset
        if ego_wpt.lane_id < 0 and lane_offset != 0:
            lane_offset *= -1

        for target_vehicle in vehicle_list:

            target_transform = target_vehicle.get_transform()
            target_location = target_transform.location
            # If the object is not in our next or current lane it's not an obstacle

            target_wpt = self._map.get_waypoint(target_location)
            if target_wpt.road_id != ego_wpt.road_id or \
                    target_wpt.lane_id != ego_wpt.lane_id + lane_offset:
                next_wpt = self._local_planner.get_incoming_waypoint_and_direction(steps=5)[0]
                if target_wpt.road_id != next_wpt.road_id or \
                        target_wpt.lane_id != next_wpt.lane_id + lane_offset:
                    continue

            if is_within_distance(target_transform, ego_transform,
                                  proximity_th, [low_angle_th, up_angle_th]):

                return (True, target_vehicle, compute_distance(target_location, ego_location))

        return (False, None, -1)

    def traffic_light_manager(self):
        """Check if vehicle should stop for a red traffic light."""
        affected, _ = self._affected_by_traffic_light(self._cached_lights)
        return affected

    def _tailgating(self, waypoint, vehicle_list):
        """
        This method is in charge of tailgating behaviors.

            :param location: current location of the agent
            :param waypoint: current waypoint of the agent
            :param vehicle_list: list of all the nearby vehicles
        """

        left_turn = waypoint.left_lane_marking.lane_change
        right_turn = waypoint.right_lane_marking.lane_change

        left_wpt = waypoint.get_left_lane()
        right_wpt = waypoint.get_right_lane()

        behind_vehicle_state, behind_vehicle, _ = self._vehicle_obstacle_detected(vehicle_list, max(
            self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, low_angle_th=160)
        if behind_vehicle_state and self._speed < get_speed(behind_vehicle):
            if (right_turn == carla.LaneChange.Right or right_turn ==
                    carla.LaneChange.Both) and waypoint.lane_id * right_wpt.lane_id > 0 and right_wpt.lane_type == carla.LaneType.Driving:
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=1)
                if not new_vehicle_state:
                    logger.debug("Tailgating, moving to the right!")
                    end_waypoint = self._local_planner.target_waypoint
                    self._behavior.tailgate_counter = 200
                    self.set_destination(end_waypoint.transform.location,
                                         right_wpt.transform.location)
            elif left_turn == carla.LaneChange.Left and waypoint.lane_id * left_wpt.lane_id > 0 and left_wpt.lane_type == carla.LaneType.Driving:
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=-1)
                if not new_vehicle_state:
                    logger.debug("Tailgating, moving to the left!")
                    end_waypoint = self._local_planner.target_waypoint
                    self._behavior.tailgate_counter = 200
                    self.set_destination(end_waypoint.transform.location,
                                         left_wpt.transform.location)

    def collision_and_car_avoid_manager(self, waypoint):
        """
        Check for collision risk with vehicles and static obstacles,
        and manage tailgating behavior.
        """
        wp_loc = waypoint.transform.location

        def dist(v):
            return v.get_location().distance(wp_loc)

        # Front scripted actors (ahead of the ego) IGNORE the ego, so their scripted cut-in /
        # brake-check still threatens it (the ego must react). Rear actors (behind the ego) keep
        # the ego in view so they don't rear-end it. Role inferred at runtime by fore/aft position.
        hero = next((v for v in self._cached_vehicles
                     if v.attributes.get("role_name") == "hero"), None)
        skip_hero_id = -1
        if hero is not None:
            tf = self._vehicle.get_transform()
            fwd = tf.get_forward_vector()
            hl = hero.get_location()
            if (tf.location.x - hl.x) * fwd.x + (tf.location.y - hl.y) * fwd.y > 0.0:
                skip_hero_id = hero.id  # this NPC is ahead of the ego -> ignore the ego

        vehicle_list = [v for v in self._cached_vehicles
                        if dist(v) < 45 and v.id != self._vehicle.id and v.id != skip_hero_id]
        vehicle_list += [s for s in self._cached_statics if dist(s) < 45]

        if self._direction == RoadOption.CHANGELANELEFT:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=-1)
        elif self._direction == RoadOption.CHANGELANERIGHT:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=1)
        else:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 3), up_angle_th=30)

            # Check for tailgating
            if not vehicle_state and self._direction == RoadOption.LANEFOLLOW \
                    and not waypoint.is_junction and self._speed > 10 \
                    and self._behavior.tailgate_counter == 0:
                self._tailgating(waypoint, vehicle_list)

        return vehicle_state, vehicle, distance

    def pedestrian_avoid_manager(self, waypoint):
        """Check for collision risk with pedestrians."""
        wp_loc = waypoint.transform.location
        walker_list = [w for w in self._cached_walkers if w.get_location().distance(wp_loc) < 10]

        if self._direction == RoadOption.CHANGELANELEFT:
            walker_state, walker, distance = self._vehicle_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=90, lane_offset=-1)
        elif self._direction == RoadOption.CHANGELANERIGHT:
            walker_state, walker, distance = self._vehicle_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=90, lane_offset=1)
        else:
            walker_state, walker, distance = self._vehicle_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 3), up_angle_th=60)

        return walker_state, walker, distance

    def car_following_manager(self, vehicle, distance, debug=False):
        """
        Module in charge of car-following behaviors when there's
        someone in front of us.

            :param vehicle: car to follow
            :param distance: distance from vehicle
            :param debug: boolean for debugging
            :return control: carla.VehicleControl
        """

        vehicle_speed = get_speed(vehicle)
        delta_v = max(1, (self._speed - vehicle_speed) / 3.6)
        ttc = distance / delta_v if delta_v != 0 else distance / np.nextafter(0., 1.)

        # Under safety time distance, slow down.
        if self._behavior.safety_time > ttc > 0.0:
            target_speed = min([
                positive(vehicle_speed - self._behavior.speed_decrease),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        # Actual safety distance area, try to follow the speed of the vehicle in front.
        elif 2 * self._behavior.safety_time > ttc >= self._behavior.safety_time:
            target_speed = min([
                max(self._min_speed, vehicle_speed),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        # Normal behavior.
        else:
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        return control

    def _scripted_lead(self):
        """Robust geometric forward-vehicle detection for scripted NPCs: the nearest vehicle ahead
        within the lane corridor, independent of CARLA road_id/lane_id (the stock lane-match check
        misses the lead across road transitions / lane-id quirks → rear-ends). Front actors (ahead
        of the ego) ignore the ego so their scripted cut-in/brake-check still threatens it.
        Returns (vehicle, longitudinal_distance) or None."""
        if not self._cached_vehicles:
            return None
        tf = self._vehicle.get_transform()
        fwd = tf.get_forward_vector()
        loc = tf.location
        rx, ry = -fwd.y, fwd.x                     # right vector (lateral)
        hero = next((x for x in self._cached_vehicles
                     if x.attributes.get("role_name") == "hero"), None)
        skip_id = -1
        if hero is not None:
            hl = hero.get_location()
            if (loc.x - hl.x) * fwd.x + (loc.y - hl.y) * fwd.y > 0.0:
                skip_id = hero.id                  # I'm ahead of the ego -> ignore it (front actor)
        best = None
        best_lon = 1e9
        for v in self._cached_vehicles:
            if v.id == self._vehicle.id or v.id == skip_id:
                continue
            dl = v.get_location()
            dx, dy = dl.x - loc.x, dl.y - loc.y
            lon = dx * fwd.x + dy * fwd.y
            lat = dx * rx + dy * ry
            if 0.0 < lon < 45.0 and abs(lat) < 1.8 and lon < best_lon:
                best_lon = lon
                best = (v, lon)
        return best

    def run_step(self, debug=False):
        """
        Execute one step of navigation.

            :param debug: boolean for debugging
            :return control: carla.VehicleControl
        """
        self._update_information()

        # Scripted NPC mode (ignore_vehicles): follow the waypoint route + per-waypoint scripted
        # speed, but GRADUALLY slow (car-following) for any vehicle ahead so it never rear-ends —
        # smooth (no 走走停停), no NPC-NPC ram. set_speed only ever CAPS the speed (the local
        # planner takes min(scripted per-wp speed, set_speed); line ~278), so this slows but never
        # speeds up the scripted profile. The ego is excluded for front actors (so the scripted
        # cut-in / brake-check threatens it) and kept for rear actors (see
        # collision_and_car_avoid_manager) — that's how rears avoid rear-ending the ego.
        if self._ignore_vehicles:
            lead = self._scripted_lead()           # robust geometric forward detection
            if lead is not None:
                veh, vlon = lead
                gap = vlon - max(veh.bounding_box.extent.y, veh.bounding_box.extent.x) \
                    - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
                v = self._speed / 3.6              # m/s (self)
                lead_v = get_speed(veh) / 3.6      # m/s (vehicle ahead, e.g. the ego)
                closing = v - lead_v
                ttc = gap / closing if closing > 0.3 else 1e9
                # Hard brake if a crash is imminent (low TTC) or we're inside the safety floor —
                # GUARANTEES no rear-end even when the ego brakes hard. Catches the case the soft
                # ACC can't (ego decelerates faster than a gentle set_speed would).
                if gap < max(self._behavior.braking_distance, 4.0) or ttc < 2.0:
                    return self.emergency_stop()
                # Smooth proportional ACC: hold a comfortable speed-dependent headway (so the rear
                # never tailgates) and converge to it gently (no 走走停停 bang-bang). set_speed only
                # caps the local planner (min with the scripted per-waypoint speed).
                desired = 6.0 + 1.5 * v
                tgt = lead_v + 0.4 * (gap - desired)
                self._local_planner.set_speed(max(0.0, tgt) * 3.6)
                return self._local_planner.run_step(debug=debug)
            self._local_planner.set_speed(_SCRIPTED_CLEAR_CAP)
            return self._local_planner.run_step(debug=debug)

        control = None
        if self._behavior.tailgate_counter > 0:
            self._behavior.tailgate_counter -= 1

        ego_vehicle_loc = self._vehicle.get_location()
        ego_vehicle_wp = self._map.get_waypoint(ego_vehicle_loc)
        
        # 1: Red lights and stops behavior
        if self.traffic_light_manager():
            return self.emergency_stop()

        # 2.1: Pedestrian avoidance behaviors
        walker_state, walker, w_distance = self.pedestrian_avoid_manager(ego_vehicle_wp)

        if walker_state:
            # Distance is computed from the center of the two cars,
            # we use bounding boxes to calculate the actual distance
            distance = w_distance - max(
                walker.bounding_box.extent.y, walker.bounding_box.extent.x) - max(
                    self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)

            # Emergency brake if the car is very close.
            if distance < self._behavior.braking_distance:
                return self.emergency_stop()

        # 2.2: Car following behaviors
        vehicle_state, vehicle, distance = self.collision_and_car_avoid_manager(ego_vehicle_wp)

        if vehicle_state:
            # Distance is computed from the center of the two cars,
            # we use bounding boxes to calculate the actual distance
            if isinstance(vehicle, carla.Vehicle):
                distance = distance - max(
                    vehicle.bounding_box.extent.y, vehicle.bounding_box.extent.x) - max(
                        self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            else:
                distance = distance - 0.5
                
            # Emergency brake if the car is very close.
            if distance < self._behavior.braking_distance:
                return self.emergency_stop()
            else:
                control = self.car_following_manager(vehicle, distance)
                
        # 3: Intersection behavior
        elif self._incoming_waypoint.is_junction and (self._incoming_direction in [RoadOption.LEFT, RoadOption.RIGHT]):
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - 5])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        # 4: Normal behavior
        else:
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
        control = self._local_planner.run_step(debug=debug)

        # 5. third-party collision detector
        third_part_collision_detector = self.collision_detect()
        if third_part_collision_detector:
            return self.emergency_stop()
        
        return control

    def emergency_stop(self):
        """
        Overwrites the throttle a brake values of a control to perform an emergency stop.
        The steering is kept the same to avoid going out of the lane when stopping during turns

            :param speed (carl.VehicleControl): control to be modified
        """
        control = carla.VehicleControl()
        control.throttle = 0.0
        control.brake = self._max_brake
        control.hand_brake = False
        return control