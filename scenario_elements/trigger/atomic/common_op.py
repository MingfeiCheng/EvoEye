import py_trees

from .base import AtomicCondition
from tools.timer import GameTime

EPSILON = 0.001

class TriggerTimer(AtomicCondition):

    def __init__(self, actor, name, duration=float("inf")):
        """
        Setup actor
        """
        super().__init__(name)
        self.logger.debug("%s.__init__()" % (self.__class__.__name__))
        self._actor = actor

        self._duration = duration
        self._start_time = 0

    def initialise(self):
        """
        Initialize the start time of this condition
        """
        self._start_time = GameTime.get_time()
        super().initialise()

    def update(self):
        """
        Check if the _actor stands still (v=0)
        """
        new_status = py_trees.common.Status.RUNNING

        if GameTime.get_time() - self._start_time > self._duration:
            new_status = py_trees.common.Status.SUCCESS
            # logger.debug('{}: duration: {} current: {}', self._actor.id, self._duration, GameTime.get_time())

        self.logger.debug("%s.update()[%s->%s]" % (self.__class__.__name__, self.status, new_status))
        return new_status
    
class WaitForHeroStart(AtomicCondition):
    """Hold (RUNNING) until the real ego (hero) starts moving, then wait `duration`
    more seconds before SUCCESS.

    The ego is a REAL ADS (e.g. Apollo) that needs a variable warm-up (perception ->
    planning) before it moves — sometimes ~1 s, sometimes ~16 s. NPCs must not start
    on the sim clock (t=0) or they finish before the ego reacts; nor can we use a fixed
    timer (the warm-up time is unknown). This condition gates the NPC's whole behavior
    sub-tree on the ego actually moving, so the interaction lands relative to the real
    ego. `duration` is the authored trigger_time, applied as a delay AFTER ego-start.
    """

    _MOVE = 0.5   # m/s — ego considered "started"

    def __init__(self, actor, name, duration=0.0):
        super().__init__(name)
        self._actor = actor
        self._duration = max(0.0, float(duration or 0.0))
        self._hero = None
        self._hero_move_time = None

    def initialise(self):
        self._hero = None
        self._hero_move_time = None
        super().initialise()

    def _find_hero(self):
        try:
            for a in self._actor.get_world().get_actors().filter('vehicle.*'):
                if a.attributes.get('role_name') in ('hero', 'ego'):
                    return a
        except Exception:
            return None
        return None

    def update(self):
        if self._hero_move_time is None:
            if self._hero is None or not self._hero.is_alive:
                self._hero = self._find_hero()
            if self._hero is not None and self._hero.is_alive:
                v = self._hero.get_velocity()
                if (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5 > self._MOVE:
                    self._hero_move_time = GameTime.get_time()
            return py_trees.common.Status.RUNNING
        if GameTime.get_time() - self._hero_move_time >= self._duration:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class StandStill(AtomicCondition):

    """
    This class contains a standstill behavior of a scenario

    Important parameters:
    - actor: CARLA actor to execute the behavior
    - name: Name of the condition
    - duration: Duration of the behavior in seconds

    The condition terminates with SUCCESS, when the actor does not move
    """

    def __init__(self, actor, name, duration=float("inf")):
        """
        Setup actor
        """
        super().__init__(name)
        self.logger.debug("%s.__init__()" % (self.__class__.__name__))
        self._actor = actor

        self._duration = duration
        self._start_time = 0

    def initialise(self):
        """
        Initialize the start time of this condition
        """
        self._start_time = GameTime.get_time()
        super().initialise()

    def update(self):
        """
        Check if the _actor stands still (v=0)
        """
        new_status = py_trees.common.Status.RUNNING
        
        if self._actor is None or not self._actor.is_alive:
            new_status = py_trees.common.Status.SUCCESS
            return new_status

        velocity_vec = self._actor.get_velocity()
        
        velocity = (velocity_vec.x ** 2 + velocity_vec.y ** 2 + velocity_vec.z ** 2) ** 0.5

        if velocity > EPSILON:
            self._start_time = GameTime.get_time()

        if GameTime.get_time() - self._start_time > self._duration:
            new_status = py_trees.common.Status.SUCCESS

        self.logger.debug("%s.update()[%s->%s]" % (self.__class__.__name__, self.status, new_status))

        return new_status