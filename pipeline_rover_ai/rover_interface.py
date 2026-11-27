"""Modular rover control and telemetry interface strictly decoupled from AI vision."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RoverTelemetry:
    position_m: float = 0.0
    distance_traveled_m: float = 0.0
    heading_deg: float = 0.0
    linear_speed_mps: float = 0.0
    angular_speed_radps: float = 0.0
    battery_pct: float = 100.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    weld_joint_id: str = "JNT-001"
    estop_active: bool = False
    connected: bool = False
    timestamp: float = 0.0


class RoverInterface(ABC):
    """Abstract rover hardware boundary.

    Safety rule: Navigation and movement commands MUST remain completely decoupled
    from defect detection outputs. An emergency stop can always be asserted
    immediately regardless of AI pipeline state.
    """

    @abstractmethod
    def connect(self) -> bool:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def send_velocity(self, linear_mps: float, angular_radps: float) -> bool:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @abstractmethod
    def emergency_stop(self) -> None:
        pass

    @abstractmethod
    def clear_emergency_stop(self) -> None:
        pass

    @abstractmethod
    def get_telemetry(self) -> RoverTelemetry:
        pass


class MockRoverInterface(RoverInterface):
    """Safe software rover simulator with velocity clamping, watchdog, and E-Stop."""

    def __init__(
        self,
        max_linear_speed_mps: float = 0.6,
        max_angular_speed_radps: float = 1.0,
        watchdog_timeout_sec: float = 2.5,
    ) -> None:
        self.max_linear_speed_mps = max_linear_speed_mps
        self.max_angular_speed_radps = max_angular_speed_radps
        self.watchdog_timeout_sec = watchdog_timeout_sec
        self._telemetry = RoverTelemetry(timestamp=time.time())
        self._last_cmd_time = time.time()

    def connect(self) -> bool:
        self._telemetry.connected = True
        self._telemetry.timestamp = time.time()
        logger.info("Connected to MockRoverInterface.")
        return True

    def disconnect(self) -> None:
        self.stop()
        self._telemetry.connected = False
        logger.info("Disconnected MockRoverInterface.")

    def send_velocity(self, linear_mps: float, angular_radps: float) -> bool:
        if not self._telemetry.connected:
            logger.warning("Ignored velocity command: rover disconnected.")
            return False
        if self._telemetry.estop_active:
            logger.warning("Blocked velocity command: EMERGENCY STOP is active.")
            self._telemetry.linear_speed_mps = 0.0
            self._telemetry.angular_speed_radps = 0.0
            return False

        self._update_odometry()
        clamped_lin = max(-self.max_linear_speed_mps, min(self.max_linear_speed_mps, float(linear_mps)))
        clamped_ang = max(-self.max_angular_speed_radps, min(self.max_angular_speed_radps, float(angular_radps)))
        self._telemetry.linear_speed_mps = round(clamped_lin, 3)
        self._telemetry.angular_speed_radps = round(clamped_ang, 3)
        self._last_cmd_time = time.time()
        self._telemetry.timestamp = self._last_cmd_time
        return True

    def move_forward(self, speed_mps: float = 0.25) -> bool:
        return self.send_velocity(abs(speed_mps), 0.0)

    def move_backward(self, speed_mps: float = 0.20) -> bool:
        return self.send_velocity(-abs(speed_mps), 0.0)

    def turn_left(self, angular_radps: float = 0.45) -> bool:
        return self.send_velocity(0.0, abs(angular_radps))

    def turn_right(self, angular_radps: float = 0.45) -> bool:
        return self.send_velocity(0.0, -abs(angular_radps))

    def stop(self) -> None:
        self._update_odometry()
        self._telemetry.linear_speed_mps = 0.0
        self._telemetry.angular_speed_radps = 0.0
        self._telemetry.timestamp = time.time()

    def emergency_stop(self) -> None:
        self._telemetry.estop_active = True
        self._telemetry.linear_speed_mps = 0.0
        self._telemetry.angular_speed_radps = 0.0
        self._telemetry.timestamp = time.time()
        logger.critical("ROVER EMERGENCY STOP TRIGGERED.")

    def clear_emergency_stop(self) -> None:
        self._telemetry.estop_active = False
        self._telemetry.timestamp = time.time()
        logger.info("Rover emergency stop cleared by operator.")

    def get_telemetry(self) -> RoverTelemetry:
        self._update_odometry()
        # Watchdog auto-stop if manual operator command stream goes stale
        if (
            self._telemetry.linear_speed_mps != 0.0 or self._telemetry.angular_speed_radps != 0.0
        ) and (time.time() - self._last_cmd_time > self.watchdog_timeout_sec):
            logger.warning("Command watchdog timeout; halting rover motors safely.")
            self._telemetry.linear_speed_mps = 0.0
            self._telemetry.angular_speed_radps = 0.0
        return RoverTelemetry(**self._telemetry.__dict__)

    def _update_odometry(self) -> None:
        now = time.time()
        dt = max(0.0, now - self._telemetry.timestamp)
        if not self._telemetry.estop_active and self._telemetry.connected:
            step_m = self._telemetry.linear_speed_mps * dt
            self._telemetry.position_m = round(
                max(0.0, self._telemetry.position_m + step_m), 3
            )
            self._telemetry.distance_traveled_m = round(
                self._telemetry.distance_traveled_m + abs(step_m), 3
            )
            self._telemetry.heading_deg = round(
                (self._telemetry.heading_deg + (self._telemetry.angular_speed_radps * 57.2958 * dt)) % 360.0, 2
            )
            if abs(self._telemetry.linear_speed_mps) > 0 or abs(self._telemetry.angular_speed_radps) > 0:
                self._telemetry.battery_pct = round(max(0.0, self._telemetry.battery_pct - 0.02 * dt), 2)
        self._telemetry.timestamp = now


class SerialRoverInterface(MockRoverInterface):
    """Serial bridge scaffold for physical UART/MCU rover motor controllers."""

    def __init__(self, port: str = "/dev/ttyUSB0", baud_rate: int = 115200, **kwargs: float) -> None:
        super().__init__(**kwargs)
        self.port = port
        self.baud_rate = baud_rate
        self._serial = None

    def connect(self) -> bool:
        try:
            import serial  # type: ignore

            self._serial = serial.Serial(self.port, self.baud_rate, timeout=0.5)
            self._telemetry.connected = True
            self._telemetry.timestamp = time.time()
            logger.info("Opened serial rover link on %s @ %d baud.", self.port, self.baud_rate)
            return True
        except Exception as exc:
            logger.error("Serial rover connection failed (%s): %s", self.port, exc)
            self._telemetry.connected = False
            return False

    def disconnect(self) -> None:
        self.stop()
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        self._telemetry.connected = False

    def send_velocity(self, linear_mps: float, angular_radps: float) -> bool:
        if not super().send_velocity(linear_mps, angular_radps):
            return False
        if self._serial is not None:
            cmd = f"VEL,{self._telemetry.linear_speed_mps:.3f},{self._telemetry.angular_speed_radps:.3f}\n"
            self._serial.write(cmd.encode("ascii"))
        return True

    def emergency_stop(self) -> None:
        super().emergency_stop()
        if self._serial is not None:
            try:
                self._serial.write(b"ESTOP,1\n")
            except Exception as exc:
                logger.error("Failed writing ESTOP over serial: %s", exc)
