import math
import random
from collections import deque
import numpy as np

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_OK = True
except ImportError:
    PYBULLET_OK = False
    print("[WARN] pybullet not found.")


# ---------------------------------------------------------------------------
# Environment constants (shared by all agents)
# ---------------------------------------------------------------------------
ARENA_HALF      = 5.0       # half-size of square arena in metres
NUM_OBSTACLES   = 8
GOAL_RADIUS     = 0.6       # distance threshold for "reached goal"
MAX_STEPS       = 500       # max steps per episode
SIM_HZ          = 240       # PyBullet physics frequency
CONTROL_HZ      = 10        # agent decision frequency
SUBSTEPS        = SIM_HZ // CONTROL_HZ

LINEAR_VEL      = 2.5       # forward speed m/s  (reduced for CPU savings)
ANGULAR_VEL     = 2.0       # turning speed rad/s

NUM_RAYS        = 12        # lidar rays, evenly spread 360°
RAY_LENGTH      = 4.0       # max lidar range metres
STATE_DIM       = NUM_RAYS + 3   # rays + goal_dist + goal_angle + heading
ACTION_DIM      = 6

# Reward shaping
R_GOAL      =  100.0
R_COLLISION =  -20.0
R_STEP      =   -0.5
R_CLOSER    =   +2.0
R_FARTHER   =   -1.0
R_LOOP      =   -0.6
R_STUCK     =   -8.0

# Anti-stuck heuristics
STUCK_WINDOW_STEPS = 22      # ~2.2s at CONTROL_HZ=10
STUCK_MOVE_EPS     = 0.18    # metres of min displacement over the window
LOOP_ACTION_STEPS  = 7       # repeated turn/idle actions before penalty

# Action map: (linear_vel, angular_vel)
ACTION_MAP = {
    0: ( LINEAR_VEL,  0.0),
    1: ( LINEAR_VEL,  ANGULAR_VEL),
    2: ( LINEAR_VEL, -ANGULAR_VEL),
    3: ( 0.0,         ANGULAR_VEL),
    4: ( 0.0,        -ANGULAR_VEL),
    5: ( 0.0,         0.0),
}


class RobotNavEnv:

    def __init__(self, render: bool = False,
                 num_obstacles: int = NUM_OBSTACLES,
                 goal_radius: float = GOAL_RADIUS,
                 max_steps: int = MAX_STEPS,
                 goal_min_dist: float = 2.5,
                 front_goal_only: bool = False,
                 fixed_goal: list[float] | tuple[float, float] | None = None,
                 random_start_heading: bool = True,
                 linear_vel: float = LINEAR_VEL,
                 angular_vel: float = ANGULAR_VEL):
        self.render_mode   = render
        self.num_obstacles = int(num_obstacles)
        self.goal_radius   = float(goal_radius)
        self.max_steps     = int(max_steps)
        self.goal_min_dist = float(goal_min_dist)
        self.front_goal_only = bool(front_goal_only)
        self.fixed_goal = (None if fixed_goal is None
                   else np.array(fixed_goal, dtype=np.float32))
        self.random_start_heading = bool(random_start_heading)
        self.linear_vel = float(linear_vel)
        self.angular_vel = float(angular_vel)
        self.action_map = {
            0: ( self.linear_vel,  0.0),
            1: ( self.linear_vel,  self.angular_vel),
            2: ( self.linear_vel, -self.angular_vel),
            3: ( 0.0,              self.angular_vel),
            4: ( 0.0,             -self.angular_vel),
            5: ( 0.0,              0.0),
        }
        self._client       = None
        self._robot_id     = None
        self._obstacle_ids = []
        self._wall_ids     = []
        self._goal_id      = None
        self._goal_pos     = None      # None → generate fresh on first reset
        self._prev_dist    = 0.0
        self._step_count   = 0
        self._connected    = False
        self._last_success = True      # triggers new goal on very first reset
        self._recent_xy    = deque(maxlen=STUCK_WINDOW_STEPS)
        self._last_action  = None
        self._repeat_count = 0
        self._connect()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def _connect(self):
        if not PYBULLET_OK:
            return
        mode = p.GUI if self.render_mode else p.DIRECT
        self._client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(),
                                  physicsClientId=self._client)
        p.setGravity(0, 0, -9.81, physicsClientId=self._client)
        if self.render_mode:
            self._setup_camera()
        self._connected = True

    def _setup_camera(self):
        p.resetDebugVisualizerCamera(
            cameraDistance=13, cameraYaw=0, cameraPitch=-70,
            cameraTargetPosition=[0, 0, 0],
            physicsClientId=self._client,
        )
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0,
                                   physicsClientId=self._client)

    # ------------------------------------------------------------------
    # World building
    # ------------------------------------------------------------------
    def _build_world(self):
        pc = self._client
        p.loadURDF("plane.urdf", physicsClientId=pc)
        self._wall_ids     = self._build_walls(pc)
        self._obstacle_ids = self._spawn_obstacles(pc)

        # Place goal marker
        gx, gy = self._goal_pos
        gcol = p.createCollisionShape(p.GEOM_SPHERE, radius=0.3,
                                      physicsClientId=pc)
        gvis = p.createVisualShape(p.GEOM_SPHERE, radius=0.35,
                                   rgbaColor=[0.0, 1.0, 0.3, 0.9],
                                   physicsClientId=pc)
        self._goal_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=gcol,
            baseVisualShapeIndex=gvis,
            basePosition=[gx, gy, 0.35],
            physicsClientId=pc,
        )

    def _build_walls(self, pc):
        h = ARENA_HALF
        specs = [
            ([0,  h, 0.5], [h, 0.1, 0.5]),
            ([0, -h, 0.5], [h, 0.1, 0.5]),
            ([ h, 0, 0.5], [0.1, h, 0.5]),
            ([-h, 0, 0.5], [0.1, h, 0.5]),
        ]
        ids = []
        for pos, half in specs:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                         physicsClientId=pc)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                      rgbaColor=[0.4, 0.4, 0.5, 1.0],
                                      physicsClientId=pc)
            ids.append(p.createMultiBody(baseMass=0,
                                         baseCollisionShapeIndex=col,
                                         baseVisualShapeIndex=vis,
                                         basePosition=pos,
                                         physicsClientId=pc))
        return ids

    def _spawn_obstacles(self, pc):
        positions, ids = [], []
        h = ARENA_HALF - 1.0
        attempts = 0
        while len(ids) < self.num_obstacles and attempts < 2000:
            attempts += 1
            x, y = random.uniform(-h, h), random.uniform(-h, h)
            if math.hypot(x, y) < 1.8:          # keep origin clear
                continue
            if math.hypot(x - self._goal_pos[0],
                          y - self._goal_pos[1]) < 1.5:  # keep goal clear
                continue
            if any(math.hypot(x-px, y-py) < 1.5 for px, py in positions):
                continue
            positions.append((x, y))
            ht = random.uniform(0.4, 0.9)
            col = p.createCollisionShape(p.GEOM_BOX,
                                         halfExtents=[0.4, 0.4, ht],
                                         physicsClientId=pc)
            vis = p.createVisualShape(p.GEOM_BOX,
                                      halfExtents=[0.4, 0.4, ht],
                                      rgbaColor=[random.uniform(0.3, 0.7),
                                                 random.uniform(0.2, 0.5),
                                                 random.uniform(0.1, 0.3), 1],
                                      physicsClientId=pc)
            ids.append(p.createMultiBody(baseMass=0,
                                         baseCollisionShapeIndex=col,
                                         baseVisualShapeIndex=vis,
                                         basePosition=[x, y, ht],
                                         physicsClientId=pc))
        return ids

    def _new_goal(self) -> np.ndarray:
        if self.fixed_goal is not None:
            return self.fixed_goal.copy()

        h = ARENA_HALF - 0.8
        for _ in range(500):
            gx, gy = random.uniform(-h, h), random.uniform(-h, h)
            if self.front_goal_only and gx < 0:
                continue
            if math.hypot(gx, gy) > self.goal_min_dist:
                return np.array([gx, gy], dtype=np.float32)
        return np.array([3.5, 3.5], dtype=np.float32)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:

        if not self._connected:
            return np.zeros(STATE_DIM, dtype=np.float32)

        # Update goal only on success (or first ever reset)
        if self._last_success or self._goal_pos is None:
            self._goal_pos = self._new_goal()
        self._last_success = False

        p.resetSimulation(physicsClientId=self._client)
        p.setGravity(0, 0, -9.81, physicsClientId=self._client)
        self._build_world()

        # Use a lightweight sphere robot to minimise CPU cost
        # Fallback: load r2d2 if sphere creation fails
        self._spawn_robot()

        for _ in range(10):   # brief settle
            p.stepSimulation(physicsClientId=self._client)

        self._step_count = 0
        self._recent_xy.clear()
        self._last_action = None
        self._repeat_count = 0
        self._recent_xy.append(self._robot_pos()[:2].copy())
        self._prev_dist  = float(np.linalg.norm(
            self._robot_pos()[:2] - self._goal_pos))
        return self._get_obs()

    def _spawn_robot(self):

        pc = self._client
        try:
            col = p.createCollisionShape(p.GEOM_BOX,
                                         halfExtents=[0.2, 0.2, 0.15],
                                         physicsClientId=pc)
            vis = p.createVisualShape(p.GEOM_BOX,
                                      halfExtents=[0.2, 0.2, 0.15],
                                      rgbaColor=[0.2, 0.4, 0.9, 1.0],
                                      physicsClientId=pc)
            self._robot_id = p.createMultiBody(
                baseMass=1.0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[0, 0, 0.2],
                baseOrientation=p.getQuaternionFromEuler(
                    [0, 0,
                     (random.uniform(-math.pi, math.pi)
                      if self.random_start_heading else 0.0)]),
                physicsClientId=pc,
            )
        except Exception:
            self._robot_id = p.loadURDF(
                "r2d2.urdf",
                basePosition=[0, 0, 0.25],
                baseOrientation=p.getQuaternionFromEuler(
                    [0, 0,
                     (random.uniform(-math.pi, math.pi)
                      if self.random_start_heading else 0.0)]),
                physicsClientId=pc,
            )

    def step(self, action: int):
        if not self._connected:
            return np.zeros(STATE_DIM, dtype=np.float32), 0.0, True, {}

        if self._last_action == action:
            self._repeat_count += 1
        else:
            self._repeat_count = 1
        self._last_action = action

        self._apply_action(action)
        for _ in range(SUBSTEPS):
            p.stepSimulation(physicsClientId=self._client)

        self._step_count += 1
        self._recent_xy.append(self._robot_pos()[:2].copy())
        obs = self._get_obs()
        reward, done, info = self._compute_reward()
        if info.get("success"):
            self._last_success = True
        return obs, reward, done, info

    # ------------------------------------------------------------------
    # Action
    # ------------------------------------------------------------------
    def _apply_action(self, action: int):

        lin, ang = self.action_map[action]
        heading  = self._robot_heading()
        vx = lin * math.cos(heading)
        vy = lin * math.sin(heading)
        p.resetBaseVelocity(
            self._robot_id,
            linearVelocity=[vx, vy, 0],
            angularVelocity=[0, 0, ang],
            physicsClientId=self._client,
        )

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        rays     = self._cast_rays()
        pos      = self._robot_pos()[:2]
        heading  = self._robot_heading()
        goal_vec = self._goal_pos - pos
        dist     = float(np.linalg.norm(goal_vec))
        angle    = math.atan2(goal_vec[1], goal_vec[0]) - heading
        angle    = (angle + math.pi) % (2 * math.pi) - math.pi  # wrap to [-π,π]

        return np.concatenate([
            rays,
            [dist / (ARENA_HALF * 2),
             angle / math.pi,
             heading / math.pi],
        ]).astype(np.float32)

    def _cast_rays(self) -> np.ndarray:
        pc      = self._client
        pos     = self._robot_pos()
        heading = self._robot_heading()
        step    = 2 * math.pi / NUM_RAYS
        z       = pos[2] + 0.05

        frm, to = [], []
        for i in range(NUM_RAYS):
            a  = heading + i * step
            dx = RAY_LENGTH * math.cos(a)
            dy = RAY_LENGTH * math.sin(a)
            frm.append([pos[0], pos[1], z])
            to.append( [pos[0]+dx, pos[1]+dy, z])

        results  = p.rayTestBatch(frm, to, physicsClientId=pc)
        readings = np.ones(NUM_RAYS, dtype=np.float32)
        for i, res in enumerate(results):
            if res[0] != self._goal_id:   # ignore hits on the goal sphere
                readings[i] = res[2]
        return readings

    # ------------------------------------------------------------------
    # Reward & termination
    # ------------------------------------------------------------------
    def _compute_reward(self):
        pos    = self._robot_pos()[:2]
        dist   = float(np.linalg.norm(pos - self._goal_pos))
        reward = R_STEP
        info   = {}

        # Progress shaping: reward getting closer, penalise moving away
        delta = self._prev_dist - dist
        reward += R_CLOSER * delta if delta > 0 else R_FARTHER * abs(delta)
        self._prev_dist = dist

        # Discourage getting trapped in repetitive turn/idle loops.
        if (self._last_action in (3, 4, 5)
                and self._repeat_count >= LOOP_ACTION_STEPS):
            reward += R_LOOP

        # Goal reached
        if dist < self.goal_radius:
            reward += R_GOAL
            info["success"] = True
            return reward, True, info

        # Collision check
        contacts = p.getContactPoints(bodyA=self._robot_id,
                                      physicsClientId=self._client)
        valid_ids = set(self._obstacle_ids) | set(self._wall_ids)
        for c in (contacts or []):
            if c[2] in valid_ids:
                reward += R_COLLISION
                info["collision"] = True
                return reward, True, info

        # Out-of-bounds safety net
        if abs(pos[0]) > ARENA_HALF or abs(pos[1]) > ARENA_HALF:
            reward += R_COLLISION
            info["out_of_bounds"] = True
            return reward, True, info

        if self._step_count >= self.max_steps:
            info["timeout"] = True
            return reward, True, info

        # If movement over the recent window is tiny, terminate as stuck.
        if len(self._recent_xy) >= STUCK_WINDOW_STEPS:
            moved = float(np.linalg.norm(self._recent_xy[-1] - self._recent_xy[0]))
            if moved < STUCK_MOVE_EPS:
                reward += R_STUCK
                info["stuck"] = True
                info["timeout"] = True
                return reward, True, info

        return reward, False, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _robot_pos(self) -> np.ndarray:
        pos, _ = p.getBasePositionAndOrientation(
            self._robot_id, physicsClientId=self._client)
        return np.array(pos, dtype=np.float32)

    def _robot_heading(self) -> float:
        _, orn = p.getBasePositionAndOrientation(
            self._robot_id, physicsClientId=self._client)
        _, _, yaw = p.getEulerFromQuaternion(orn)
        return float(yaw)

    def close(self):
        if self._connected and PYBULLET_OK:
            try:
                p.disconnect(physicsClientId=self._client)
            except Exception:
                pass
            self._connected = False

    def __del__(self):
        self.close()
