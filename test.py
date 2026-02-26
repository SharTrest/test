# test.py
import pytest
import numpy as np
from dataclasses import dataclass
from typing import Dict

@dataclass
class Telemetry:
    orientation: np.ndarray
    angular_velocity: np.ndarray
    thruster_status: Dict[str, bool]
    fuel_level: float
    mode: str


class OnboardSoftware:
    
    def __init__(self):
        self.mode = "NORMAL"
        self.orientation = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.thrusters = {"roll": False, "pitch": False, "yaw": False}
        self.fuel = 100.0
        self.safe_mode_threshold = 20.0      # ← оптимальный баланс
        self.damping = 0.98
        self.deadband_pos = 3.0
        self.deadband_vel = 4.0
    
    def _normalize_angle(self, x: float) -> float:
        return (x + 180) % 360 - 180
    
    def control_loop(self, target_orientation: np.ndarray, dt: float = 0.1) -> Telemetry:
        target = np.array([self._normalize_angle(a) for a in target_orientation])
        
        if self.fuel <= 0.0:
            self.mode = "IDLE"
            self.thrusters = {k: False for k in self.thrusters}
            return self._get_telemetry()
        
        if np.max(np.abs(self.angular_velocity)) >= self.safe_mode_threshold:
            self.mode = "SAFE"
            self.thrusters = {k: False for k in self.thrusters}
            return self._get_telemetry()
        
        error = target - self.orientation
        control = 0.5 * error - 0.25 * self.angular_velocity
        control = np.clip(control, -7, 7)
        
        if (np.max(np.abs(error)) < self.deadband_pos and 
            np.max(np.abs(self.angular_velocity)) < self.deadband_vel):
            self.thrusters = {k: False for k in self.thrusters}
        else:
            self.thrusters = {
                "roll":  abs(control[0]) > 0.5,
                "pitch": abs(control[1]) > 0.5,
                "yaw":   abs(control[2]) > 0.5
            }
        
        self.angular_velocity += control * dt * 0.3
        self.angular_velocity *= self.damping
        self.orientation += self.angular_velocity * dt
        self.orientation = np.array([self._normalize_angle(x) for x in self.orientation])
        
        if any(self.thrusters.values()):
            self.fuel -= 0.1 * dt
        
        return self._get_telemetry()
    
    def exit_safe_mode(self):
        if self.mode == "SAFE":
            self.mode = "NORMAL"
            self.angular_velocity *= 0.2
    
    def _get_telemetry(self) -> Telemetry:
        return Telemetry(
            orientation=self.orientation.copy(),
            angular_velocity=self.angular_velocity.copy(),
            thruster_status=self.thrusters.copy(),
            fuel_level=round(self.fuel, 4),
            mode=self.mode
        )


@pytest.fixture
def sc():
    return OnboardSoftware()


def test_normal_orientation_control(sc):
    initial_fuel = sc.fuel
    target = np.array([5.0, -3.0, 8.0])
    for _ in range(400):
        tm = sc.control_loop(target)
        if np.allclose(tm.orientation, target, atol=1.5):
            break
    assert tm.mode == "NORMAL"
    assert np.allclose(tm.orientation, target, atol=1.5)
    assert tm.fuel_level < initial_fuel - 0.05
    assert not any(tm.thruster_status.values())


def test_fuel_exhaustion(sc):
    sc.fuel = 0.0
    tm = sc.control_loop(np.array([10., 0., 0.]))
    assert tm.mode == "IDLE"
    assert not any(tm.thruster_status.values())


def test_large_deviation(sc):
    target = np.array([90., 0., 0.])
    for _ in range(1500):
        tm = sc.control_loop(target)
    assert tm.mode == "NORMAL"
    assert np.allclose(tm.orientation, target, atol=6.0)


@pytest.mark.parametrize("initial_velocity, expected_mode", [
    (np.array([10.0, 5.0, 0.0]), "NORMAL"),
    (np.array([22.0, 0.0, 12.0]), "SAFE"),   # max=22 >= 20
    (np.array([0.0, 25.0, 0.0]), "SAFE"),    # max=25 >= 20
])
def test_safe_mode_activation(sc, initial_velocity, expected_mode):
    sc.angular_velocity = initial_velocity.copy()
    tm = sc.control_loop(np.zeros(3))
    assert tm.mode == expected_mode
    if expected_mode == "SAFE":
        assert not any(tm.thruster_status.values())


def test_safe_mode_recovery(sc):
    sc.angular_velocity = np.array([22., 0., 0.])
    tm = sc.control_loop(np.zeros(3))
    assert tm.mode == "SAFE"
    sc.exit_safe_mode()
    tm = sc.control_loop(np.zeros(3))
    assert tm.mode == "NORMAL"


def test_zero_deviation(sc):
    target = np.zeros(3)
    tm = sc.control_loop(target)
    assert not any(tm.thruster_status.values())

def test_zero_deviation(sc):

    target = np.zeros(3)
    tm = sc.control_loop(target)
    
    assert tm.mode == "NORMAL"
    assert not any(tm.thruster_status.values()), f"Двигатели включились: {tm.thruster_status}"
    assert tm.fuel_level == 100.0                
    
    sc.orientation = np.array([10., 20., -5.])        
    target = sc.orientation.copy()                   
    
    tm = sc.control_loop(target)
    
    assert tm.mode == "NORMAL"
    assert not any(tm.thruster_status.values()), f"Двигатели включились: {tm.thruster_status}"
    assert tm.fuel_level == pytest.approx(100.0, abs=0.01)


@pytest.mark.parametrize("target, min_fuel_drop", [
    (np.array([10., 0., 0.]),  0.4),
    (np.array([45., 30., -20.]), 2.8),
    (np.array([90., 60., 40.]),  5)
])
def test_fuel_consumption(sc, target, min_fuel_drop):
    initial_fuel = sc.fuel
    for _ in range(1000):           
        tm = sc.control_loop(target)
        
        if np.allclose(tm.orientation, target, atol=0):
            break
    

    assert tm.mode == "NORMAL"
    assert tm.fuel_level < initial_fuel - min_fuel_drop * 0.4     
    assert not any(tm.thruster_status.values())

def test_safe_mode_full_cycle(sc):
    assert sc.mode == "NORMAL"
    
    dangerous_velocity = np.array([0.0, 28.0, 5.0])
    sc.angular_velocity = dangerous_velocity.copy()
    
    tm = sc.control_loop(np.zeros(3))
    assert tm.mode == "SAFE"
    assert not any(tm.thruster_status.values())
    
    velocity_before_exit = tm.angular_velocity.copy()
    
    sc.exit_safe_mode()
    
    tm_after = sc.control_loop(np.zeros(3))
    assert tm_after.mode == "NORMAL"
    
    assert np.max(np.abs(tm_after.angular_velocity)) < np.max(np.abs(velocity_before_exit)) * 0.7
    

if __name__ == "__main__":
    pytest.main(["-v", "--tb=short","test.py"])