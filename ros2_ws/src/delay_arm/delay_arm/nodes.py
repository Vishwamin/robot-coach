"""ROS 2 nodes. Topics (all std_msgs/Float64MultiArray unless noted):
  /cmd_raw   operator -> link      [t_sent_s, c1, c2]
  /cmd_rx    link -> receiver      [t_sent_s, c1, c2]   (delayed, jittered, some packets dropped)
  /cmd_arm   receiver -> arm       [u1, u2]
  /target    operator -> arm       [tick, x, y]  (ground truth target, not sent over the link)
  /joint_states (sensor_msgs/JointState), /hand_trail (visualization_msgs/Marker), /path_error_cm
"""
import heapq
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float64
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from . import core as C


def _now_s(node):
    return node.get_clock().now().nanoseconds * 1e-9


def _arr(v):
    m = Float64MultiArray(); m.data = [float(x) for x in v]; return m


class OperatorNode(Node):
    def __init__(self):
        super().__init__("operator")
        for k, v in dict(skill=0.6, lam=0.5, base_ms=100.0, jitter_ms=50.0, seed=1).items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        dnom = int(round(g("base_ms") / 10 + g("jitter_ms") / 10))
        self.op = C.Operator(g("skill"), g("lam"), dnom, np.random.default_rng(int(g("seed"))))
        self.pub = self.create_publisher(Float64MultiArray, "cmd_raw", 10)
        self.tgt = self.create_publisher(Float64MultiArray, "target", 10)
        self.t0 = None
        self.timer = self.create_timer(C.DT, self.tick)
        self.get_logger().info(f"operator: skill {g('skill')}, help {g('lam')}, nominal delay {dnom} steps")

    def tick(self):
        now = _now_s(self)
        if self.t0 is None:
            self.t0 = now
        n = int(round((now - self.t0) / C.DT))
        self.pub.publish(_arr([now, *self.op.cmd(n)]))
        p = C.PATH[n % C.NSTEP]
        self.tgt.publish(_arr([n % C.NSTEP, p[0], p[1]]))


class LinkNode(Node):
    def __init__(self):
        super().__init__("link")
        for k, v in dict(base_ms=100.0, jitter_ms=50.0, loss=0.1, burst=True, seed=2, blackout_start_s=-1.0, blackout_len_s=0.0, blackout_period_s=0.0).items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        self.lk = C.LinkEmulator(g("base_ms"), g("jitter_ms"), g("loss"), bool(g("burst")), np.random.default_rng(int(g("seed"))))
        self.bo = (g("blackout_start_s"), g("blackout_len_s"), g("blackout_period_s"))
        self.heap, self.cnt, self.t0, self.dropped, self.sent = [], 0, None, 0, 0
        self.pub = self.create_publisher(Float64MultiArray, "cmd_rx", 10)
        self.create_subscription(Float64MultiArray, "cmd_raw", self.on_raw, 100)
        self.create_timer(0.001, self.flush)
        self.create_timer(5.0, lambda: self.get_logger().info(f"link: sent {self.sent}, dropped {self.dropped}"))

    def on_raw(self, msg):
        now = _now_s(self)
        if self.t0 is None:
            self.t0 = now
        self.sent += 1
        d = self.lk.packet()
        rel = now - self.t0
        r = rel % self.bo[2] if self.bo[2] > 0 else rel          # period > 0 repeats the blackout every period
        if self.bo[0] >= 0 and self.bo[0] <= r < self.bo[0] + self.bo[1]:
            d = None
        if d is None:
            self.dropped += 1
            return
        heapq.heappush(self.heap, (now + d, self.cnt, list(msg.data))); self.cnt += 1

    def flush(self):
        now = _now_s(self)
        while self.heap and self.heap[0][0] <= now:
            self.pub.publish(_arr(heapq.heappop(self.heap)[2]))


class ReceiverNode(Node):
    def __init__(self):
        super().__init__("receiver")
        self.declare_parameter("strategy", "kalman")
        self.declare_parameter("shield", "bounded")
        self.rx = C.Receiver(C.QREF[0], self.get_parameter("strategy").value, self.get_parameter("shield").value)
        self.pub = self.create_publisher(Float64MultiArray, "cmd_arm", 10)
        self.create_subscription(Float64MultiArray, "cmd_rx", self.on_rx, 100)
        self.create_timer(C.DT, self.tick)

    def on_rx(self, msg):
        ts, c1, c2 = msg.data
        self.rx.on_packet(ts / C.DT, [c1, c2])

    def tick(self):
        self.pub.publish(_arr(self.rx.step(_now_s(self) / C.DT)))


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm")
        self.pl = C.Plant(C.QREF[0]); self.u = C.QREF[0].copy(); self.tgt = None
        self.sq, self.n, self.last_tick = 0.0, 0, -1
        self.trail = []
        self.create_subscription(Float64MultiArray, "cmd_arm", lambda m: setattr(self, "u", np.array(m.data)), 10)
        self.create_subscription(Float64MultiArray, "target", lambda m: setattr(self, "tgt", np.array(m.data)), 10)
        self.js = self.create_publisher(JointState, "joint_states", 10)
        self.err = self.create_publisher(Float64, "path_error_cm", 10)
        self.mk = self.create_publisher(Marker, "hand_trail", 10)
        self.create_timer(C.DT, self.tick)

    def tick(self):
        q = self.pl.step(self.u)
        j = JointState(); j.header.stamp = self.get_clock().now().to_msg(); j.name = ["joint1", "joint2"]; j.position = [float(q[0]), float(q[1])]
        self.js.publish(j)
        h = C.fk(q)
        if self.tgt is None:
            return
        e = float(np.linalg.norm(h - self.tgt[1:3]))
        self.err.publish(Float64(data=100 * e))
        self.sq += e * e; self.n += 1
        tick = int(self.tgt[0])
        if tick < self.last_tick:        # a lap finished
            self.get_logger().info(f"lap RMS path error: {100 * np.sqrt(self.sq / max(self.n, 1)):.2f} cm")
            self.sq, self.n, self.trail = 0.0, 0, []
        self.last_tick = tick
        self.trail.append(Point(x=float(h[0]), y=float(h[1]), z=0.0))
        m = Marker(); m.header.frame_id = "base_link"; m.header.stamp = j.header.stamp; m.ns = "trail"; m.id = 0
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD; m.scale.x = 0.004
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.5, 0.9, 1.0
        m.points = self.trail
        self.mk.publish(m)


def _spin(cls):
    rclpy.init()
    node = cls()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


def operator_main(): _spin(OperatorNode)
def link_main(): _spin(LinkNode)
def receiver_main(): _spin(ReceiverNode)
def arm_main(): _spin(ArmNode)
