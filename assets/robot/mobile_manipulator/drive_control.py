"""주행(모바일 베이스) 쪽 모듈 — 로봇팔 모듈과 독립.

시뮬레이터 안에서 실제 바퀴 구동은 USD 에 들어 있는 Ranger 원본 OmniGraph
(`steering_wheel_controller`: /arm_robot/cmd_vel 구독 → 4륜 조향각/바퀴 속도 → ArticulationController) 가 담당한다.
이 모듈은 그 바깥에서 쓰는 두 가지를 제공한다.

- BaseMotionMonitor : 차체 속도로 '정지 상태'를 판정 (팔 동작 허용 인터록)
- RosDriveCommander : rclpy 로 /arm_robot/cmd_vel 발행 + /arm_robot/odom 수신 (테스트/데모용, Nav2 가 있으면 불필요)

set_world_pose 같은 순간이동은 쓰지 않는다. 움직임은 오직 cmd_vel → 바퀴 물리 구동으로만 일어난다.
"""

import numpy as np

import mm_config as C


class BaseMotionMonitor:
    """정지 판정 (히스테리시스):
    - 진입: cmd_vel 이 0 이고 선/각속도가 STOP 임계값 이하로 hold_s 동안 유지
    - 해제: cmd_vel 입력이 들어오거나 속도가 MOVE 임계값을 넘을 때
    속도는 저역통과 필터를 거친 값으로 판정한다.
    """

    def __init__(self, lin_thresh=C.BASE_STOP_LIN_VEL, ang_thresh=C.BASE_STOP_ANG_VEL, hold_s=C.BASE_STOP_HOLD_S,
                 move_lin=C.BASE_MOVE_LIN_VEL, move_ang=C.BASE_MOVE_ANG_VEL, filter_tau=C.BASE_SPEED_FILTER_TAU):
        self.filter_tau = filter_tau
        self.lin_thresh = lin_thresh
        self.ang_thresh = ang_thresh
        self.move_lin = move_lin
        self.move_ang = move_ang
        self.hold_s = hold_s
        self.reset()

    def reset(self):
        self._still_time = 0.0
        self.stationary = False
        self.lin_speed = 0.0
        self.ang_speed = 0.0

    def update(self, lin_vel, ang_vel, dt, cmd_active=False):
        """lin_vel/ang_vel: 월드 좌표 차체 속도 (m/s, rad/s). cmd_active: 0이 아닌 cmd_vel 이 들어오는 중인지"""
        # 저역통과(EMA): 팔 반작용 시 바퀴 접지 stick-slip 으로 생기는 한 프레임짜리 속도 스파이크를 무시
        a = dt / (self.filter_tau + dt) if self.filter_tau > 0 else 1.0
        self.lin_speed += a * (float(np.linalg.norm(np.asarray(lin_vel)[:2])) - self.lin_speed)
        self.ang_speed += a * (float(abs(np.asarray(ang_vel)[2])) - self.ang_speed)
        if self.stationary:
            if cmd_active or self.lin_speed > self.move_lin or self.ang_speed > self.move_ang:
                self.stationary = False
                self._still_time = 0.0
            return self.stationary
        still = (self.lin_speed < self.lin_thresh) and (self.ang_speed < self.ang_thresh) and not cmd_active
        self._still_time = self._still_time + dt if still else 0.0
        self.stationary = self._still_time >= self.hold_s
        return self.stationary


class RosDriveCommander:
    """rclpy Twist 발행기. isaacsim.ros2.bridge 를 켠 뒤에 생성해야 내부 rclpy 를 쓸 수 있다."""

    def __init__(self, node, namespace=C.ROS_NAMESPACE):
        from geometry_msgs.msg import Twist  # noqa: WPS433 (bridge 활성화 후 import)
        from nav_msgs.msg import Odometry

        self._Twist = Twist
        self.node = node
        self.pub = node.create_publisher(Twist, f"/{namespace}/{C.TOPIC_CMD_VEL}", 10)
        self.last_odom = None
        self.odom_count = 0
        node.create_subscription(Odometry, f"/{namespace}/{C.TOPIC_ODOM}", self._on_odom, 10)
        self.cmd = (0.0, 0.0, 0.0)

    def _on_odom(self, msg):
        self.last_odom = msg
        self.odom_count += 1

    def set(self, vx=0.0, vy=0.0, wz=0.0):
        self.cmd = (float(vx), float(vy), float(wz))

    def stop(self):
        self.set(0.0, 0.0, 0.0)

    @property
    def active(self):
        return any(abs(v) > 1e-6 for v in self.cmd)

    def publish(self):
        """매 프레임 호출 (cmd_vel 은 계속 흘러가는 '방송' 데이터라 주기적으로 보내야 한다)"""
        m = self._Twist()
        m.linear.x, m.linear.y, m.angular.z = self.cmd
        self.pub.publish(m)

    def odom_pose(self):
        if self.last_odom is None:
            return None
        p = self.last_odom.pose.pose.position
        q = self.last_odom.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return np.array([p.x, p.y]), float(yaw)
