#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32

import serial
import logging
import time

PORT = "/dev/kathi_arduino"
BAUD = 115200


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("kathi_driver")


class KathiDriver(Node):

    def __init__(self):

        super().__init__("kathi_driver")

        logger.info("Starting KATHI motor driver")

        self.ser = None
        self.connect_serial()

        ##################################################
        # ROS interfaces
        ##################################################

        self.create_subscription(
            Twist,
            "/cmd_vel",
            self.cmd_callback,
            10
        )

        self.voltage_pub = self.create_publisher(
            Float32,
            "/battery_voltage",
            10
        )

        ##################################################
        # state
        ##################################################

        self.voltage = None
        self.low_battery_warned = False
        self.last_voltage_log = time.time()

        ##################################################
        # timers
        ##################################################

        self.create_timer(0.01, self.read_serial)

    ########################################################
    # Serial connection
    ########################################################

    def connect_serial(self):

        while rclpy.ok():

            try:

                self.ser = serial.Serial(PORT, BAUD, timeout=1)

                logger.info(f"Connected to {PORT}")

                return

            except Exception as e:

                logger.warning(f"Waiting for Arduino: {e}")

                time.sleep(1)

    ########################################################
    # Send velocity command
    ########################################################

    def cmd_callback(self, msg):

        linear = msg.linear.x
        angular = msg.angular.z

        cmd = f"V {linear:.3f} {angular:.3f}\n"

        try:

            self.ser.write(cmd.encode())

        except Exception as e:

            logger.error(f"Serial write error: {e}")

            self.connect_serial()

    ########################################################
    # Read Arduino telemetry
    ########################################################

    def read_serial(self):

        if self.ser is None:
            return

        if not self.ser.in_waiting:
            return

        try:

            line = self.ser.readline().decode(errors="ignore").strip()

        except Exception as e:

            logger.error(f"Serial read error: {e}")

            self.connect_serial()

            return

        if not line:
            return

        parts = line.split()

        if parts[0] != "STATE":
            return

        if len(parts) != 8:

            logger.warning(f"Bad STATE line: {line}")

            return

        try:

            _, lt, rt, lv, rv, pl, pr, v = parts

            v = float(v)

        except Exception:

            logger.warning(f"Parse error: {line}")

            return

        ##################################################
        # ignore invalid readings
        ##################################################

        if v <= 0.1:
            return

        ##################################################
        # store voltage
        ##################################################

        self.voltage = v

        ##################################################
        # publish voltage
        ##################################################

        msg = Float32()
        msg.data = v

        self.voltage_pub.publish(msg)

        ##################################################
        # log occasionally
        ##################################################

        now = time.time()

        if now - self.last_voltage_log > 2.0:

            logger.info(f"Battery voltage: {v:.2f}V")

            self.last_voltage_log = now

        ##################################################
        # low battery warning (once)
        ##################################################

        if v < 11.2 and not self.low_battery_warned:

            logger.warning(f"LOW BATTERY: {v:.2f}V")

            self.low_battery_warned = True

        if v > 11.5:
            self.low_battery_warned = False


def main(args=None):

    rclpy.init(args=args)

    node = KathiDriver()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()