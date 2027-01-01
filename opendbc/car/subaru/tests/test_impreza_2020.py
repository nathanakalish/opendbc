"""Astralpilot's driving for SUBARU_IMPREZA_2020 (../impreza_2020), and that no other car gets any of it"""
import math
import random
import unittest
import unittest.mock
from typing import Any

import numpy as np

from opendbc.can import CANPacker, CANParser
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.subaru.impreza_2020 import carcontroller, carstate
from opendbc.car.subaru.impreza_2020.carcontroller import get_dash_set_speed
from opendbc.car.subaru.impreza_2020.carstate import BRAKE_CHECK_FRAMES, BRAKE_CHECK_MIN, MANUAL_GEAR_FRAMES, CarState, LaneKeepButton
from opendbc.car.subaru.impreza_2020.cruise_taps import ANSWER_FRAMES, ENGAGED_FRAMES, HIGHEST, QUIET_FRAMES, TAP_FRAMES, TRIES, CruiseTaps, taps_needed
from opendbc.car.subaru.impreza_2020.gas_brake import (ACCEL_RATE_LIMIT, BRAKE_ONSET_FRAMES, BRAKE_ONSET_RATE, CORRECTION_DELAY, CORRECTION_GAIN,
                                                       CORRECTION_MAX, LAUNCH_ACCEL_MAX, RELEASE_ACCEL_MAX, RELEASE_HOLD_FRAMES, RIPPLE_CORRECTION,
                                                       RIPPLE_SLOPE, RIPPLE_SPEED_BP, RippleFilter)
from opendbc.car.subaru.impreza_2020.low_set_speed import HOLD_FRAMES, HOLD_STEP_FRAMES, LowSetSpeed
from opendbc.car.subaru.impreza_2020.steer_guard import ANGLE_OFF, ANGLE_ON, MIN_REQUEST_FRAMES, MOVE_FRAMES, SteerGuard
from opendbc.car.subaru.impreza_2020.tuning import GasBrake as P
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC, CanBus, CarControllerParams, SubaruSafetyFlags
from opendbc.safety.tests.libsafety import libsafety_py

LongCtrlState = structs.CarControl.Actuators.LongControlState


def make_car(platform=CAR.SUBARU_IMPREZA_2020, alpha_long=True) -> Any:
  CP = CarInterface.get_params(platform, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release=False, docs=False)
  return CarInterface(CP)


class LaunchRig:
  """The openpilot-longitudinal controller of a Crosstrek standing on a grade, driven frame by frame with the
  longControlState and request controlsd would send, and read back through the frames it puts on the bus.

  controlsd copies LongControl's state into CarControl before it runs LongControl's update, so by default each state
  reaches the controller one frame after the request it goes with, as on the car."""

  def __init__(self, grade_pct, lcs_lag=True):
    self.ci = make_car()
    CP = self.ci.CP
    assert CP.openpilotLongitudinalControl
    self.ci.update([])  # the camera's message copies the ES builders forward
    self.cp = CANParser(DBC[CP.carFingerprint][Bus.pt], [("ES_Brake", 20), ("ES_Distance", 20), ("ES_Status", 20)],
                        CanBus.main)
    self.accel_long = ACCELERATION_DUE_TO_GRAVITY * math.sin(math.atan(grade_pct / 100))
    self.nanos = 0
    self.lcs_lag = lcs_lag
    self.lcs_last = LongCtrlState.off

  @property
  def cc(self):
    return self.ci.CC.gas_brake

  def step(self, lcs, accel, v_ego=0.0, brake_pressed=False, long_active=True, a_ego=None, gas_pressed=False):
    """a_ego: the car's measured acceleration. Moving, it defaults to the request (the car delivers what is asked, so the
    proportional correction stays out of the way); at a standstill, 0. The accelerometer reads it plus the grade."""
    CS = structs.CarState()
    CS.vEgo = v_ego
    CS.vEgoRaw = v_ego
    CS.standstill = v_ego == 0.0
    CS.brakePressed = brake_pressed
    CS.gasPressed = gas_pressed
    CS.aEgo = (accel if v_ego > 0.0 else 0.0) if a_ego is None else a_ego
    self.ci.CS.out = CS
    assert isinstance(self.ci.CS, carstate.CarState)
    self.ci.CS.accel_long = self.accel_long + CS.aEgo

    CC = structs.CarControl()
    CC.enabled = long_active
    CC.latActive = long_active
    CC.longActive = long_active
    CC.actuators.accel = accel
    CC.actuators.longControlState = self.lcs_last if self.lcs_lag else lcs
    self.lcs_last = lcs
    _, can_sends = self.ci.apply(CC.as_reader(), self.nanos)
    self.nanos += int(DT_CTRL * 1e9)
    self.cp.update([(self.nanos, can_sends)])
    return self.cp.vl["ES_Brake"]["Brake_Pressure"], self.cp.vl["ES_Distance"]["Cruise_Throttle"]

  @property
  def rpm(self):
    return self.cp.vl["ES_Status"]["Cruise_RPM"]

  def hold(self, frames=300):
    # stopping ramps the request to stopAccel at 1 m/s^3, as longcontrol does
    out = self.step(LongCtrlState.stopping, -0.01)
    for i in range(1, frames):
      out = self.step(LongCtrlState.stopping, max(-0.01 * (i + 1), self.ci.CP.stopAccel))
    assert self.cc.holding
    return out

  def go(self, frames, accel=0.4):
    return [self.step(LongCtrlState.pid, accel) for _ in range(frames)]

  def stop_flag(self, frames, **kwargs):
    return [self.step(LongCtrlState.stopping, -0.01 * (i + 1), **kwargs) for i in range(frames)]


class TestLaunchCommit(unittest.TestCase):
  """A go from a hold keeps launching through a brief return of the planner's stop flag"""

  def test_launch_carried_through_stop_flag(self):
    for grade_pct in (0.0, 6.0, -4.0):
      for lcs_lag in (True, False):
        with self.subTest(grade_pct=grade_pct, lcs_lag=lcs_lag):
          rig = LaunchRig(grade_pct, lcs_lag)
          brake, _ = rig.hold()
          assert brake >= P.HOLD_BRAKE * 0.95
          launch = rig.go(80)
          flag = rig.stop_flag(30)
          after = rig.go(20)
          assert not rig.cc.holding
          # the go's own request is held through the flag, so nothing on the bus changes: no hold, no shut throttle,
          # and downhill no more brake or less than the go asked for
          assert all(out == launch[-1] for out in flag + after)
          assert launch[-1][0] < P.HOLD_BRAKE / 4
          if grade_pct >= 0:
            assert launch[-1][1] > P.THROTTLE_INACTIVE

  def test_stale_state_frame_keeps_the_go_request(self):
    # the stopping ramp's first value (-0.01) reaches the controller still tagged pid; it is not a go to remember
    rig = LaunchRig(0.0, lcs_lag=False)
    rig.hold()
    launch = rig.go(80)
    flag = [rig.step(LongCtrlState.pid, -0.01)] + rig.stop_flag(40)
    assert all(out == launch[-1] for out in flag)
    assert math.isclose(rig.cc.launch_accel, 0.4, abs_tol=1e-6)

  def test_held_request_is_capped(self):
    # a real stop inside the window gets at most LAUNCH_ACCEL_MAX until the car moves off
    rig = LaunchRig(0.0)
    rig.hold()
    launch = rig.go(100, accel=0.9)
    flag = rig.stop_flag(30)
    ref = LaunchRig(0.0)
    ref.hold()
    capped = ref.go(100, accel=LAUNCH_ACCEL_MAX)
    assert launch[-1][1] > capped[-1][1]
    assert flag[-1] == capped[-1]
    # a go request is passed through uncapped, during the commit too
    assert rig.go(30, accel=0.9)[-1] == launch[-1]

  def test_short_go_still_holds(self):
    # chatter behind a creeping lead, a go shorter than the 0.15 s debounce, is held as before
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(10)
    out = rig.stop_flag(100)
    assert rig.cc.holding
    assert rig.cc.launch_frames == 0
    assert out[-1][1] == P.THROTTLE_MIN
    assert out[-1][0] >= P.HOLD_BRAKE

  def test_go_past_debounce_is_committed(self):
    rig = LaunchRig(6.0)
    rig.hold()
    launch = rig.go(20)
    out = rig.stop_flag(50)
    assert not rig.cc.holding
    assert rig.cc.launch_frames > 0
    assert out[-1][0] == 0 and out[-1][1] > P.THROTTLE_INACTIVE
    assert out[-1][1] >= launch[-1][1] - 50  # the rate limiter is still bringing the go's request in

  def test_commit_times_out(self):
    # a car that does not move off within 2 s of the go is held again
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    out = rig.stop_flag(400)
    assert all(b == 0 and t > P.THROTTLE_INACTIVE for b, t in out[:150])
    assert any(b >= P.HOLD_BRAKE * 0.5 for b, _ in out[150:250])
    assert rig.cc.holding
    assert out[-1][1] == P.THROTTLE_MIN
    assert out[-1][0] >= P.HOLD_BRAKE

  def test_moving_off_ends_commit(self):
    # at VEGO_STOPPING the planner's own flags clear, so a later stop is a real one
    rig = LaunchRig(0.0)
    rig.hold()
    rig.go(40)
    rig.step(LongCtrlState.pid, 0.4, v_ego=0.35)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(50, v_ego=0.2)
    assert out[-1][1] == P.THROTTLE_MIN
    assert out[-1][0] > 0

  def test_stopping_state_past_vego_stopping(self):
    # the model's flag can outlast VEGO_STOPPING by 0.16 s: the commit has ended, and the controller
    # follows LongControl's stopping ramp as a request, as without the commit, without the hold
    rig = LaunchRig(0.0)
    rig.hold()
    launch = rig.go(80)
    out = [rig.step(LongCtrlState.stopping, -0.01 * (i + 1), v_ego=0.0 if i < 10 else 0.31) for i in range(26)]
    assert all(o == launch[-1] for o in out[:10])
    assert rig.cc.launch_frames == 0
    assert not rig.cc.holding and rig.cc.hold_brake == 0.0
    assert out[-1][1] == P.THROTTLE_MIN
    assert 0 < out[-1][0] < P.HOLD_BRAKE

  def test_brake_press_ends_commit(self):
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    out = rig.stop_flag(50, brake_pressed=True)
    assert rig.cc.launch_frames == 0
    assert rig.cc.holding
    assert out[-1][1] == P.THROTTLE_MIN

  def test_disengage_ends_commit(self):
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    rig.step(LongCtrlState.off, 0.0, long_active=False)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(100)
    assert rig.cc.holding
    assert out[-1][1] == P.THROTTLE_MIN

  def test_commit_after_override_resume(self):
    # within a second of an override at a standstill a negative request latches the hold; the stop flag during a commit
    # is not one
    rig = LaunchRig(6.0)
    rig.hold()
    rig.step(LongCtrlState.off, 0.0, long_active=False)
    for i in range(20):
      rig.step(LongCtrlState.stopping, max(-0.01 * (i + 1), rig.ci.CP.stopAccel))
    assert rig.cc.holding and rig.cc.resume_frames > 0
    launch = rig.go(40)
    flag = rig.stop_flag(20)
    assert rig.cc.resume_frames > 0
    assert not rig.cc.holding
    assert all(out == launch[-1] for out in flag)

  def test_no_commit_without_go(self):
    # a stopped lead close ahead: the planner never asks to go, and the hold stays
    rig = LaunchRig(0.0)
    rig.hold(1000)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(200)
    assert rig.cc.launch_frames == 0
    assert all(b >= P.HOLD_BRAKE and t == P.THROTTLE_MIN for b, t in out)


class TestLongCorrection(unittest.TestCase):
  """The correction against the request from CORRECTION_DELAY ago. At 22 mph, below where RippleFilter slows it"""
  DELAY = round(CORRECTION_DELAY / DT_CTRL)

  def drive(self, frames, accel, a_ego, v_ego=10.0, lcs=LongCtrlState.pid, rig=None):
    rig = rig or LaunchRig(0.0, lcs_lag=False)
    for i in range(frames):
      out = rig.step(lcs, accel(i) if callable(accel) else accel, v_ego=v_ego,
                     a_ego=a_ego(i) if callable(a_ego) else a_ego)
    return rig, out

  def test_corrects_a_lasting_shortfall(self):
    rig, (_, thr) = self.drive(200, 0.8, 0.3)
    self.assertAlmostEqual(rig.cc.correction, CORRECTION_GAIN * 0.5, places=4)
    _, (_, thr_ok) = self.drive(200, 0.8, 0.8)
    self.assertGreater(thr, thr_ok)

  def test_trims_an_overshoot(self):
    rig, _ = self.drive(200, 0.5, 0.9)
    self.assertAlmostEqual(rig.cc.correction, CORRECTION_GAIN * -0.4, places=4)

  def test_leaves_the_cars_own_lag_alone(self):
    # the request steps to 0.8 and reaches the car through ACCEL_RATE_LIMIT (0.04 a frame); the car follows that
    # ramp CORRECTION_DELAY later, as it does on the road: the correction stays out of it
    worst = 0.0
    rig = LaunchRig(0.0, lcs_lag=False)
    for i in range(300):
      rig.step(LongCtrlState.pid, 0.0 if i < 50 else 0.8, v_ego=10.0,
               a_ego=min(max((i - 50 - self.DELAY) * 0.04, 0.0), 0.8))
      worst = max(worst, abs(rig.cc.correction))
    self.assertLess(worst, 0.02)
    self.assertAlmostEqual(rig.cc.correction, 0.0, places=6)

  def test_clipped(self):
    rig, _ = self.drive(300, 1.0, -1.0)
    self.assertAlmostEqual(rig.cc.correction, CORRECTION_MAX, places=4)
    self.assertLessEqual(rig.cc.correction, CORRECTION_MAX)
    rig, _ = self.drive(300, 0.1, 1.5)
    self.assertAlmostEqual(rig.cc.correction, -CORRECTION_MAX, places=4)

  def test_off_while_braking(self):
    for a_ego in (0.0, -2.0):
      with self.subTest(a_ego=a_ego):
        rig, _ = self.drive(300, -1.0, a_ego)
        self.assertAlmostEqual(rig.cc.correction, 0.0, places=6)

  def test_bumps_in_the_measurement_barely_move_the_brake(self):
    # a 1 Hz swing of 0.4 m/s^2 in aEgo that the car's accelerometer does not see, around a steady -1.0 request at speed
    rig, brake = LaunchRig(0.0, lcs_lag=False), []
    for i in range(1000):
      swing = 0.4 * math.sin(2 * math.pi * i * DT_CTRL)
      rig.accel_long = -swing
      out = rig.step(LongCtrlState.pid, -1.0, v_ego=25.0, a_ego=-1.0 + swing)
      if i >= 600:
        brake.append(out[0])
    self.assertLess((max(brake) - min(brake)) / 2, 0.4 * 0.17 * 185)

  def test_off_at_a_crawl_and_while_stopping(self):
    rig, _ = self.drive(200, 0.8, 0.0, v_ego=2.0)
    self.assertEqual(rig.cc.correction, 0.0)
    rig, _ = self.drive(200, -0.8, 0.0, v_ego=5.0, lcs=LongCtrlState.stopping)
    self.assertEqual(rig.cc.correction, 0.0)

  def test_waits_for_a_full_history_after_engaging(self):
    rig, _ = self.drive(200, 0.8, 0.3)
    rig.step(LongCtrlState.off, 0.0, v_ego=10.0, long_active=False)
    self.assertEqual(len(rig.cc.asked), 0)
    for _ in range(self.DELAY):
      rig.step(LongCtrlState.pid, 0.8, v_ego=10.0, a_ego=0.3)
      self.assertEqual(rig.cc.correction, 0.0)
    for _ in range(250):
      rig.step(LongCtrlState.pid, 0.8, v_ego=10.0, a_ego=0.3)
    self.assertAlmostEqual(rig.cc.correction, CORRECTION_GAIN * 0.5, places=4)


class TestRipple(unittest.TestCase):
  """At speed the ripples of the road stay out of the throttle, slopes and lasting errors don't"""
  def drive(self, a_ego, accel_long=None, v_ego=31.0, frames=2000, rig=None):
    rig, out = rig or LaunchRig(0.0, lcs_lag=False), []
    for i in range(frames):
      rig.accel_long = accel_long(i * DT_CTRL) if accel_long is not None else 0.0
      out.append(rig.step(LongCtrlState.pid, 0.0, v_ego=v_ego, a_ego=a_ego(i * DT_CTRL))[1])
    return rig, out

  @staticmethod
  def swing(out):
    return (max(out[1000:]) - min(out[1000:])) / 2

  def test_ripples_stay_out(self):
    # 0.17 m/s^2 at 1.3 Hz in aEgo that the car's accelerometer, coarse and slow, does not follow
    def ripple(t):
      return 0.17 * math.sin(2 * math.pi * 1.3 * t)
    _, fast = self.drive(ripple, lambda t: -ripple(t))
    with unittest.mock.patch.object(RippleFilter, "update", lambda self, x, v_ego: x):
      _, before = self.drive(ripple, lambda t: -ripple(t))
    self.assertGreater(self.swing(before), 90)
    self.assertLess(self.swing(fast), 0.25 * self.swing(before))

  def test_slopes_and_errors_come_through(self):
    def step(t):
      return 0.0 if t < 10.0 else 0.6
    for a_ego, accel_long in ((lambda t: 0.0, step), (lambda t: -step(t), None)):
      _, out = self.drive(a_ego, accel_long, frames=2500)
      with unittest.mock.patch.object(RippleFilter, "update", lambda self, x, v_ego: x):
        _, before = self.drive(a_ego, accel_long, frames=2500)
      # never further behind than the two bands are wide, and all of it in the end
      band = (RIPPLE_SLOPE + RIPPLE_CORRECTION) * 1600
      self.assertLess(max(abs(x - y) for x, y in zip(out, before, strict=True)), band)
      self.assertLess(abs(out[-1] - before[-1]), 15)
      self.assertGreater(before[-1] - before[900], 200)

  def test_low_speed_is_as_before(self):
    def ripple(t):
      return 0.2 * math.sin(2 * math.pi * 1.3 * t)
    for v_ego in (4.0, 8.0, RIPPLE_SPEED_BP[0]):
      _, out = self.drive(ripple, v_ego=v_ego, frames=600)
      with unittest.mock.patch.object(RippleFilter, "update", lambda self, x, v_ego: x):
        _, before = self.drive(ripple, v_ego=v_ego, frames=600)
      self.assertEqual(out, before)

  def test_filter(self):
    f = RippleFilter(0.1)
    self.assertAlmostEqual(f.update(1.0, 30.0), 0.9)
    for x in (0.05, -0.05) * 500:
      self.assertLess(abs(f.update(x, 30.0) - f.slow.x), 0.02)
    f.reset()
    self.assertEqual(f.slow.x, 0.0)

  def test_small_lasting_errors_are_made_up_in_full(self):
    # half a band, from the road or from the car
    for a_ego, accel_long in ((lambda t: 0.0, lambda t: 0.04), (lambda t: -0.04, None)):
      _, out = self.drive(a_ego, accel_long, frames=1200)
      with unittest.mock.patch.object(RippleFilter, "update", lambda self, x, v_ego: x):
        _, before = self.drive(a_ego, accel_long, frames=1200)
      self.assertLess(abs(out[-1] - before[-1]), 5)

  def test_forgets_the_correction_under_the_drivers_foot(self):
    rig, _ = self.drive(lambda t: -0.5, frames=600)
    self.assertGreater(abs(rig.cc.correction_ripple.slow.x), 0.05)
    rig.step(LongCtrlState.off, 0.0, v_ego=31.0, long_active=False)
    self.assertEqual(rig.cc.correction_ripple.slow.x, 0.0)

  def test_comes_in_with_the_speed(self):
    # no step in the throttle anywhere between the two speeds
    rig = LaunchRig(0.0, lcs_lag=False)
    rig.accel_long, out = 0.06, []
    for i in range(1500):
      out.append(rig.step(LongCtrlState.pid, 0.0, v_ego=11.0 + max(i - 700, 0) * 6.0 / 800, a_ego=0.0)[1])
    self.assertLess(max(abs(x - y) for x, y in zip(out[701:], out[700:], strict=False)), 12)


class TestBrakeOnset(unittest.TestCase):
  """After the driver's gas the brake comes on gently. Firm requests keep the full rate"""

  @staticmethod
  def frames_to(rig, accel, v_ego=15.0):
    for i in range(1, 400):
      rig.step(LongCtrlState.pid, accel, v_ego=v_ego)
      if abs(rig.cc.accel_last - accel) < 1e-6:
        return i
    raise AssertionError("never reached")

  @staticmethod
  def after_override(settled_frames=0):
    rig = LaunchRig(0.0, lcs_lag=False)
    rig.step(LongCtrlState.off, 0.0, v_ego=15.0, long_active=False)
    for _ in range(settled_frames):
      rig.step(LongCtrlState.pid, 0.0, v_ego=15.0)
    return rig

  def test_after_the_gas(self):
    self.assertAlmostEqual(self.frames_to(self.after_override(), -1.5) * DT_CTRL, 1.5 / BRAKE_ONSET_RATE, delta=0.02)

  def test_only_the_backstop_while_engaged(self):
    for accel in (-0.5, -1.5, -2.0, -3.5):
      with self.subTest(accel=accel):
        self.assertAlmostEqual(self.frames_to(self.after_override(BRAKE_ONSET_FRAMES), accel), -accel / ACCEL_RATE_LIMIT, delta=1.01)

  def test_firm_braking_after_the_gas_is_at_the_backstop(self):
    for accel in (-2.6, -3.5):
      with self.subTest(accel=accel):
        self.assertAlmostEqual(self.frames_to(self.after_override(), accel), -accel / ACCEL_RATE_LIMIT, delta=1.01)

  def test_throttle_still_drops_and_brake_still_releases_at_the_backstop(self):
    rig = self.after_override(BRAKE_ONSET_FRAMES)
    self.frames_to(rig, 1.2)
    rig.step(LongCtrlState.pid, -1.0, v_ego=15.0)
    self.assertAlmostEqual(rig.cc.accel_last, 1.2 - ACCEL_RATE_LIMIT, places=6)
    self.frames_to(rig, -1.0)
    rig.step(LongCtrlState.pid, 0.0, v_ego=15.0)
    self.assertAlmostEqual(rig.cc.accel_last, -1.0 + ACCEL_RATE_LIMIT, places=6)


class TestGasRelease(unittest.TestCase):
  """After the driver's gas the request starts at what the car is doing, so the throttle doesn't sag to nothing first, and never above what is asked, so
  behind a braking car it brakes no later"""

  @staticmethod
  def lift(a_ego, v_ego=15.0, gap_frames=2, gas_frames=100):
    rig = LaunchRig(0.0, lcs_lag=False)
    for _ in range(gas_frames):
      rig.step(LongCtrlState.off, 0.0, v_ego=v_ego, long_active=False, a_ego=a_ego, gas_pressed=True)
    for _ in range(gap_frames):  # the pedal is up, longActive not back yet
      rig.step(LongCtrlState.off, 0.0, v_ego=v_ego, long_active=False, a_ego=a_ego)
    return rig

  def test_no_throttle_under_the_pedal(self):
    rig = self.lift(1.5, gap_frames=0)
    self.assertEqual(rig.step(LongCtrlState.off, 0.0, v_ego=15.0, long_active=False, a_ego=1.5, gas_pressed=True),
                     (0, P.THROTTLE_INACTIVE))

  def test_carries_on_from_the_cars_acceleration(self):
    rig = self.lift(1.5)
    rig.step(LongCtrlState.pid, 1.4, v_ego=15.0, a_ego=1.5)
    self.assertAlmostEqual(rig.cc.accel_last, 1.4, places=6)
    for _ in range(4):
      _, thr = rig.step(LongCtrlState.pid, 1.4, v_ego=15.0, a_ego=1.5)
    settled = LaunchRig(0.0, lcs_lag=False)
    for _ in range(300):
      _, want = settled.step(LongCtrlState.pid, 1.4, v_ego=15.0, a_ego=1.4)
    self.assertGreater(thr, want - 150)

  def test_never_above_the_first_request(self):
    for a_ego, accel in ((2.0, 0.6), (1.5, 0.0), (1.0, 1.4)):
      with self.subTest(a_ego=a_ego, accel=accel):
        rig = self.lift(a_ego)
        rig.step(LongCtrlState.pid, accel, v_ego=15.0, a_ego=a_ego)
        self.assertLessEqual(rig.cc.accel_last, accel + 1e-6)

  def test_braking_is_never_later(self):
    # a lead brakes, the driver lifts: the brake is on in the frame it was with the command starting from zero
    def frames(rig, accel, a_ego):
      for n in range(1, 200):
        if rig.step(LongCtrlState.pid, accel, v_ego=12.0, a_ego=a_ego)[0] > 0:
          return n
      raise AssertionError("no brake")
    for accel in (-1.0, -3.5):
      for a_ego in (0.0, 1.0, 2.0):
        with self.subTest(a_ego=a_ego, accel=accel):
          self.assertEqual(frames(self.lift(a_ego), accel, a_ego), frames(self.lift(a_ego, gap_frames=RELEASE_HOLD_FRAMES + 2), accel, a_ego))

  def test_a_request_that_falls_is_followed_at_the_backstop(self):
    rig = self.lift(1.5)
    rig.step(LongCtrlState.pid, 1.4, v_ego=15.0, a_ego=1.5)
    rig.step(LongCtrlState.pid, 0.0, v_ego=15.0, a_ego=1.5)
    self.assertAlmostEqual(rig.cc.accel_last, 1.4 - ACCEL_RATE_LIMIT, places=6)

  def test_only_after_the_gas_and_bounded(self):
    # engaged without a pedal, or long after it: from zero as before
    for rig in (self.lift(1.5, gas_frames=0, gap_frames=5), self.lift(1.5, gap_frames=RELEASE_HOLD_FRAMES + 1)):
      rig.step(LongCtrlState.pid, 1.4, v_ego=15.0, a_ego=1.5)
      self.assertAlmostEqual(rig.cc.accel_last, ACCEL_RATE_LIMIT, places=6)
    rig = self.lift(3.5)
    self.assertEqual(rig.cc.accel_last, RELEASE_ACCEL_MAX)
    rig = self.lift(-0.8)
    self.assertEqual(rig.cc.accel_last, 0.0)


class TestThrottleCeilingAndRatio(unittest.TestCase):
  """The throttle ceiling, which the panda has as well, and the CVT request's slope by speed"""

  @staticmethod
  def settle(v_ego, accel, rig=None, frames=400):
    rig = rig or LaunchRig(0.0, lcs_lag=False)
    for _ in range(frames):
      out = rig.step(LongCtrlState.pid, accel, v_ego=v_ego)
    return rig, out[1]

  def test_ceiling_points(self):
    for v_ego, limit in ((0.5, 2618 + (3006 - 2618) * 0.5 / 6.5), (6.5, 3006), (10.0, 3553), (13.5, 4100), (25.0, 4100)):
      with self.subTest(v_ego=v_ego):
        _, thr = self.settle(v_ego, 3.0)
        self.assertEqual(thr, int(limit))

  def test_ratio_slope_by_speed(self):
    for v_ego, raised in ((15.0, False), (20.0, False), (25.0, True), (27.5, True), (33.0, False)):
      with self.subTest(v_ego=v_ego):
        rig, _ = self.settle(v_ego, 0.8)
        with unittest.mock.patch.object(P, "RPM_PER_THROTTLE_V", [0.64] * len(P.RPM_PER_THROTTLE_V)):
          old, _ = self.settle(v_ego, 0.8)
        if raised:
          self.assertGreater(rig.rpm, old.rpm + 50)
        else:
          self.assertEqual(rig.rpm, old.rpm)


class TestBrakeTaper(unittest.TestCase):
  """Between 5 and 9 m/s the brakes get BRAKE_TAPER_V of their counts. Nothing changes below 4 m/s, from 10 m/s up, or at the floor"""

  @staticmethod
  def settle(v_ego, accel, taper=True, grade_pct=0.0, frames=200):
    rig = LaunchRig(grade_pct, lcs_lag=False)
    with unittest.mock.patch.object(P, "BRAKE_TAPER_V", P.BRAKE_TAPER_V if taper else [1.0] * len(P.BRAKE_TAPER_V)):
      for _ in range(frames):
        out = rig.step(LongCtrlState.pid, accel, v_ego=v_ego)
    return out[0]

  def test_moderate_braking_tapered_in_band(self):
    for v_ego in (5.0, 7.0, 9.0):
      for accel in (-1.0, -1.75, -2.25):
        with self.subTest(v_ego=v_ego, accel=accel):
          base, tapered = self.settle(v_ego, accel, taper=False), self.settle(v_ego, accel)
          assert base > 100
          # counts are whole on the bus
          assert abs(tapered - 0.87 * base) <= 1.0, (base, tapered)

  def test_unchanged_outside_band(self):
    for v_ego in (1.0, 3.0, 4.0, 10.0, 15.0, 25.0):
      for accel in (-0.8, -1.75, -2.5):
        with self.subTest(v_ego=v_ego, accel=accel):
          assert self.settle(v_ego, accel) == self.settle(v_ego, accel, taper=False)

  def test_blends_between(self):
    for v_lo, v_hi in ((4.0, 5.0), (9.0, 10.0)):
      v_ego = (v_lo + v_hi) / 2
      base, tapered = self.settle(v_ego, -1.75, taper=False), self.settle(v_ego, -1.75)
      assert 0.87 * base + 1 < tapered < base - 1, (v_ego, base, tapered)

  def test_fades_out_toward_the_floor(self):
    floor_blend = P.ACCEL_MIN + 0.5  # FULL_BRAKE_SPAN
    for v_ego in (5.0, 7.0, 9.0):
      with self.subTest(v_ego=v_ego):
        # from the floor's blend down, every count is kept, and the floor itself is untouched
        for accel in (floor_blend, floor_blend - 0.2, P.ACCEL_MIN):
          assert self.settle(v_ego, accel) == self.settle(v_ego, accel, taper=False)
        assert self.settle(v_ego, P.ACCEL_MIN) == int(np.interp(v_ego, P.BRAKE_MAX_BP, P.BRAKE_MAX_V))
        # half way into the fade, half the taper
        base, tapered = self.settle(v_ego, floor_blend + 0.25, taper=False), self.settle(v_ego, floor_blend + 0.25)
        assert abs(tapered - (1 - 0.13 / 2) * base) <= 1.0, (base, tapered)

  def test_hold_unchanged(self):
    rig = LaunchRig(0.0)
    brake, _ = rig.hold()
    assert brake >= P.HOLD_BRAKE * 0.95
    with unittest.mock.patch.object(P, "BRAKE_TAPER_V", [1.0] * len(P.BRAKE_TAPER_V)):
      assert LaunchRig(0.0).hold() == (brake, _)

  def test_taper_on_a_grade(self):
    # the taper scales the law's counts after the grade term, so a climb or descent keeps its share
    for grade_pct in (-6.0, 6.0):
      with self.subTest(grade_pct=grade_pct):
        base = self.settle(7.0, -1.75, taper=False, grade_pct=grade_pct)
        tapered = self.settle(7.0, -1.75, grade_pct=grade_pct)
        assert base > 50
        assert abs(tapered - 0.87 * base) <= 1.0, (base, tapered)


class GuardRig:
  """carstate fed the frames the brake guard reads: wheel speeds, the car's brake pressure, the camera's ES_Brake and
  the pedals, with es_brake_sent as carcontroller leaves it."""

  def __init__(self):
    self.ci = make_car()
    CP = self.ci.CP
    assert CP.openpilotLongitudinalControl
    self.packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    self.nanos = 0
    self.counter = 0

  def frame(self, v=25.0, pressure=0, sent=0, cam_fault=0, brake=False, gas=False, with_pressure=True):
    kph = v * 3.6
    msgs = [self.packer.make_can_msg("Wheel_Speeds", CanBus.main, {"FL": kph, "FR": kph, "RL": kph, "RR": kph,
                                                                    "COUNTER": self.counter}),
            self.packer.make_can_msg("ES_Brake", CanBus.camera, {"Cruise_Brake_Fault": cam_fault, "COUNTER": self.counter}),
            self.packer.make_can_msg("Brake_Status", CanBus.main, {"Brake": int(brake), "COUNTER": self.counter}),
            self.packer.make_can_msg("Throttle", CanBus.main, {"Throttle_Pedal": 20 if gas else 0, "COUNTER": self.counter})]
    if with_pressure:
      msgs.append(self.packer.make_can_msg("Brake_Pressure_L_R", CanBus.main,
                                           {"Brake_1": pressure, "Brake_2": pressure, "COUNTER": self.counter}))
    self.counter = (self.counter + 1) % 16
    self.nanos += int(DT_CTRL * 1e9)
    self.ci.CS.es_brake_sent = sent
    cs = self.ci.update([(self.nanos, msgs)])
    return cs

  def run(self, frames, **kw):
    return [self.frame(**kw).accFaulted for _ in range(frames)]


class TestBrakeGuard(unittest.TestCase):
  """A car that acknowledges every brake request and brakes for none. Either sign of it stays until a restart ("Cruise Fault: Restart the Car")"""

  def test_fresh_start_is_clean(self):
    r = GuardRig()
    self.assertFalse(any(r.run(300, v=0.0)))
    self.assertFalse(r.ci.CS.camera_faulted_at_start)

  def test_camera_faulted_at_start_latches(self):
    r = GuardRig()
    self.assertTrue(r.run(3, v=30.0, cam_fault=1)[-1])
    self.assertTrue(all(r.run(200, v=30.0, cam_fault=0)), "stays until restart")

  def test_camera_fault_after_start_is_normal(self):
    # The camera faults under openpilot long on most drives (45-97% of moving time); only a fault at start counts.
    r = GuardRig()
    r.run(10, v=0.0)
    self.assertFalse(any(r.run(500, v=25.0, cam_fault=1)))

  def test_rolling_start_with_a_healthy_camera_is_clean(self):
    r = GuardRig()  # a cold boot while rolling
    self.assertFalse(any(r.run(300, v=4.5)))

  def test_no_pressure_trips_after_half_a_second(self):
    r = GuardRig()
    r.run(10)
    out = r.run(BRAKE_CHECK_FRAMES + 5, sent=BRAKE_CHECK_MIN + 100, pressure=0)
    self.assertFalse(any(out[:BRAKE_CHECK_FRAMES - 1]))
    self.assertTrue(out[-1])
    self.assertTrue(all(r.run(200, sent=0, pressure=0)), "stays until restart")

  def test_braking_that_works_is_clean(self):
    r = GuardRig()
    r.run(10)
    self.assertFalse(any(r.run(500, sent=BRAKE_CHECK_MIN + 300, pressure=40)))

  def test_short_lag_is_clean(self):
    r = GuardRig()
    r.run(10)
    for _ in range(20):
      self.assertFalse(any(r.run(BRAKE_CHECK_FRAMES - 2, sent=BRAKE_CHECK_MIN, pressure=0)))
      self.assertFalse(any(r.run(5, sent=BRAKE_CHECK_MIN, pressure=10)))

  def test_not_judged_below_the_floor_slow_or_on_a_pedal(self):
    # with_pressure=False: the car's pressure message stops after the warm-up, and a stale 0 is not a reading
    for kw in (dict(sent=BRAKE_CHECK_MIN - 1), dict(sent=600, v=2.0), dict(sent=600, brake=True), dict(sent=600, gas=True),
               dict(sent=600, with_pressure=False)):
      r = GuardRig()
      r.run(10)
      self.assertFalse(any(r.run(300, pressure=0, **{"v": 25.0, **kw})), kw)

  def test_controller_reports_what_it_sent(self):
    rig = LaunchRig(0)
    rig.step(LongCtrlState.pid, -2.0, v_ego=20.0)
    for _ in range(100):
      brake, _ = rig.step(LongCtrlState.pid, -2.0, v_ego=20.0)
    self.assertGreater(brake, BRAKE_CHECK_MIN)
    self.assertAlmostEqual(rig.ci.CS.es_brake_sent, brake, delta=40)
    rig.step(LongCtrlState.off, 0.0, v_ego=20.0, long_active=False)
    self.assertEqual(rig.ci.CS.es_brake_sent, 0)


class TestBrakeTouch(unittest.TestCase):
  """A foot resting on the pedal closes the stop lamp switch and not the brake switch"""

  def _rig(self, alpha_long=True):
    self.ci, self.packer, self.nanos, self.counter = make_car(alpha_long=alpha_long), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt]), 0, 0
    self._run(5, 0, 0)

  def _run(self, frames, foot, switch, sent=0):
    out = []
    for _ in range(frames):
      msgs = [self.packer.make_can_msg("BodyInfo", CanBus.main, {"BRAKE": foot, "COUNTER": self.counter}),
              self.packer.make_can_msg("Brake_Status", CanBus.main, {"Brake": switch, "COUNTER": self.counter})]
      self.counter, self.nanos = (self.counter + 1) % 16, self.nanos + int(DT_CTRL * 1e9)
      self.ci.CS.es_brake_sent = sent
      cs = self.ci.update([(self.nanos, msgs)])
      out.append(cs.brakePressed)
    return out

  def test_a_resting_foot_is_the_brake_after_a_tenth(self):
    self._rig()
    self.assertFalse(any(self._run(50, 0, 0, sent=74)))
    out = self._run(20, 1, 0, sent=74)
    self.assertEqual(out.index(True), 10)
    self.assertTrue(all(out[10:]))
    self.assertTrue(all(self._run(100, 1, 0)), "openpilot let go of the brakes, the foot is still there")
    self.assertTrue(all(self._run(5, 1, 1)))
    self.assertFalse(any(self._run(5, 0, 0)))

  def test_a_press_is_as_quick_as_before(self):
    self._rig()
    self.assertTrue(self._run(1, 1, 1, sent=300)[0])

  def test_a_pulse_as_our_own_lamps_light_is_not_a_foot(self):
    self._rig()
    self.assertFalse(any(self._run(4, 1, 0, sent=400) + self._run(20, 0, 0, sent=600) + self._run(9, 1, 0, sent=600)))

  def test_no_change_without_openpilots_brakes(self):
    self._rig()
    self.assertFalse(any(self._run(100, 1, 0)), "the ECM cancels by itself here")

  def test_easing_off_after_a_press_at_a_stop_is_as_before(self):
    # engaged with the brake held: the next press must still be a rising edge, as the panda sees one
    self._rig()
    self.assertTrue(all(self._run(50, 1, 1, sent=300)))
    self.assertFalse(any(self._run(100, 1, 0, sent=300)))
    self.assertTrue(self._run(1, 1, 1, sent=300)[0])

  def test_stock_longitudinal_keeps_the_switch_alone(self):
    self._rig(alpha_long=False)
    self.assertFalse(any(self._run(100, 1, 0, sent=74)))


class TestCameraOff(unittest.TestCase):
  """With its view blocked the camera switches itself off. It says so with Cruise_On, which would put the white cruise icon on the cluster, and beeps"""

  def _cluster(self, main, soft_disable, alert=0, alpha_long=True, enabled=False, frames=100):
    ci = make_car(alpha_long=alpha_long)
    CP, packer = ci.CP, CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    parser = CANParser(DBC[CP.carFingerprint][Bus.pt], [("ES_DashStatus", 10), ("ES_LKAS_State", 10)], CanBus.main)
    CC, beeps = structs.CarControl(), 0
    CC.enabled = enabled
    for i in range(300 + frames):
      off = soft_disable and i >= 300
      c = {"COUNTER": i % 16}
      dash = {"Cruise_On": 1, "Cruise_Soft_Disable": 1, "PCB_Off": 1} if off else {"Cruise_On": main, "Display_Own_Car": 1}
      msgs = [packer.make_can_msg("CruiseControl", CanBus.main, c | {"Cruise_On": main}), packer.make_can_msg("Dashlights", CanBus.main, c | {"UNITS": 1}),
              packer.make_can_msg("ES_DashStatus", CanBus.camera, c | dash),
              packer.make_can_msg("ES_LKAS_State", CanBus.camera, c | {"LKAS_Alert": alert if 335 <= i < 355 else 0})]
      ci.update([(int(i * DT_CTRL * 1e9), msgs)])
      _, can_sends = ci.apply(CC.as_reader(), i)
      parser.update([(i, can_sends)])
      beeps += parser.vl["ES_LKAS_State"]["LKAS_Alert"] == 24
    return parser.vl["ES_DashStatus"], beeps

  def test_the_normal_screen_stays(self):
    before, _ = self._cluster(0, False)
    after, beeps = self._cluster(0, True, alert=24)
    shown = ("Cruise_On", "Cruise_Activated_Dash", "Cruise_Disengaged_Dash", "Display_Own_Car", "Cruise_Soft_Disable", "Cruise_Status_Msg", "Cruise_Fault")
    self.assertEqual([after[s] for s in shown], [before[s] for s in shown])
    self.assertEqual((after["Cruise_On"], after["Cruise_Disengaged_Dash"], after["Display_Own_Car"]), (0, 0, 1))
    self.assertEqual(beeps, 0)

  def test_the_cars_own_main_shows_as_before(self):
    for soft_disable in (False, True):
      dash, _ = self._cluster(1, soft_disable)
      self.assertEqual((dash["Cruise_On"], dash["Cruise_Disengaged_Dash"]), (1, 1))

  def test_other_beeps_and_stock_long_are_left_alone(self):
    self.assertGreater(self._cluster(0, False, alert=24)[1], 0)
    dash, beeps = self._cluster(0, True, alert=24, alpha_long=False)
    self.assertEqual((dash["Cruise_On"], dash["Cruise_Soft_Disable"]), (1, 1))
    self.assertGreater(beeps, 0)


class TestSteeringLamp(unittest.TestCase):
  """The cluster's lane keeping lamp says whether openpilot steers, which it can do without cruise, and not do with it"""

  def test_green_only_while_it_steers(self):
    for alpha_long in (False, True):
      ci, packer = make_car(alpha_long=alpha_long), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
      parser = CANParser(DBC[ci.CP.carFingerprint][Bus.pt], [("ES_LKAS_State", 10)], CanBus.main)
      for enabled, steers in ((True, True), (True, False), (False, True), (False, False)):
        CC = structs.CarControl()
        CC.enabled, CC.latActive = enabled, steers
        for i in range(30):
          msgs = [packer.make_can_msg("CruiseControl", CanBus.main, {"COUNTER": i % 16, "Cruise_On": 1}),
                  packer.make_can_msg("ES_LKAS_State", CanBus.camera, {"COUNTER": i % 16})]
          ci.update([(int(i * DT_CTRL * 1e9), msgs)])
          parser.update([(i, ci.apply(CC.as_reader(), i)[1])])
        self.assertEqual(parser.vl["ES_LKAS_State"]["LKAS_Dash_State"] == 2, steers, (alpha_long, enabled, steers))


class CameraSetSpeed:
  """The camera's set speed by the rules in low_set_speed.py: never under 20, a tap as the button comes up, 1 at a time held.
  Its message comes every 0.1 s."""
  def __init__(self, hold_frames=78, hold_step_frames=75):
    self.number, self.engaged, self.sent, self.frame = 0, False, 0, 0
    self.hold_frames, self.hold_step_frames = hold_frames, hold_step_frames
    self.held, self.button, self.counts, self.gas_frames = 0, 0, False, 1000

  def step(self, button, v_mph, gas):
    self.gas_frames = 0 if gas else self.gas_frames + 1
    gas = self.gas_frames <= 86
    if button and not self.button:
      self.held, self.counts = 0, self.engaged
    elif button:
      self.held += 1
      if self.held == 6 and not self.engaged:
        self.engaged = True
        self.number = max(round(v_mph), 20) if button < 0 or self.number == 0 else self.number
      if self.counts and self.held >= self.hold_frames and (self.held - self.hold_frames) % self.hold_step_frames == 0:
        self.number = max(self.number + button, 20)
    elif self.button and self.counts and self.held < self.hold_frames:
      if self.button < 0 and gas and v_mph > self.number:
        self.number = round(v_mph)
      else:
        self.number = max((-(-self.number // 5) - 1) * 5, 20) if self.button < 0 else (self.number // 5 + 1) * 5
    self.button = button
    self.frame += 1
    if self.frame % 10 == 0:
      self.sent = self.number
    return self.sent


class TestLowSetSpeed(unittest.TestCase):
  """A set speed of openpilot's own under the camera's 20 mph"""

  def setUp(self):
    self.camera, self.low, self.v, self.gas, self.available, self.log = CameraSetSpeed(), LowSetSpeed(), 0.0, False, True, []

  def run_for(self, seconds, button=0):
    for _ in range(round(seconds * 100)):
      sent = self.camera.step(button, self.v, self.gas)
      self.log.append(self.low.update(self.available, self.camera.engaged, button < 0, button > 0, sent, self.v / 2.23694, self.gas))
      self.assertLessEqual(self.log[-1], max(sent, 20))
    return self.log[-1]

  def press(self, button, seconds=0.1, wait=1.0):
    self.run_for(seconds, button)
    return self.run_for(wait)

  def cancel(self):
    self.camera.engaged = False
    self.run_for(1.0)

  def test_set_takes_the_present_speed(self):
    for v, expected in ((0.0, 20), (3.0, 20), (4.4, 20), (4.6, 5), (5.4, 5), (12.4, 12), (17.0, 17), (19.4, 19), (19.6, 20), (20.0, 20), (41.0, 41)):
      with self.subTest(v=v):
        self.setUp()
        self.v = v
        self.run_for(1.0)
        self.assertEqual(self.press(-1), expected)

  def test_taps(self):
    self.v = 12.0
    self.run_for(1.0)
    self.press(-1)
    self.assertEqual([self.press(1) for _ in range(4)], [15, 20, 25, 30])
    self.assertEqual([self.press(-1) for _ in range(7)], [25, 20, 15, 10, 5, 5, 5])

  def test_down_from_the_highway_and_back(self):
    self.v = 38.0
    self.run_for(1.0)
    self.press(-1)
    self.assertEqual([self.press(-1) for _ in range(6)], [35, 30, 25, 20, 15, 10])
    self.assertEqual([self.press(1) for _ in range(3)], [15, 20, 25])

  def test_quick_taps(self):
    self.v = 30.0
    self.run_for(1.0)
    self.press(-1)
    for _ in range(4):
      self.press(-1, 0.05, 0.08)
    self.assertEqual(self.run_for(1.0), 10)

  def test_never_under_20_it_is_the_cars(self):
    # the car's number passes through untouched, frame by frame
    self.v = 47.0
    random.seed(1)
    self.run_for(1.0)
    self.press(-1)
    for _ in range(60):
      button = 1 if self.camera.number <= 30 else random.choice((-1, 1))
      for held in (button,) * random.randint(4, 200), (0,) * random.randint(8, 150):
        for b in held:
          sent = self.camera.step(b, self.v, self.gas)
          if self.camera.number > 25:
            self.assertEqual(self.low.update(True, self.camera.engaged, b < 0, b > 0, sent, self.v / 2.23694, self.gas), sent)
          else:
            self.low.update(True, self.camera.engaged, b < 0, b > 0, sent, self.v / 2.23694, self.gas)

  def test_held_down_goes_by_one(self):
    self.v = 20.0
    self.run_for(1.0)
    self.press(-1)
    seconds = (HOLD_FRAMES + 2.5 * HOLD_STEP_FRAMES) / 100
    self.assertEqual(self.press(-1, seconds), 17)
    self.assertEqual(self.press(-1, 20.0), 5)
    self.assertEqual(self.press(-1), 5)

  def test_held_up_goes_with_the_cars(self):
    for hold, step in ((78, 75), (60, 25), (130, 100)):  # and whatever else the car's own timing is
      with self.subTest(hold=hold, step=step):
        self.setUp()
        self.camera = CameraSetSpeed(hold, step)
        self.v = 12.0
        self.run_for(1.0)
        self.press(-1)
        self.assertEqual(self.press(1, (hold + 3.5 * step) / 100), 16)
        self.assertEqual(self.camera.number, 24)

  def test_held_down_through_the_floor(self):
    self.v = 23.0
    self.run_for(1.0)
    self.press(-1)
    self.press(-1, 4.0)
    self.assertLess(self.log[-1], 20)
    steps = [a - b for a, b in zip(self.log[:-1], self.log[1:], strict=True) if a != b]
    self.assertEqual(set(steps[-3:]), {1})

  def test_kept_for_resume_and_dropped_by_set(self):
    self.v = 10.0
    self.run_for(1.0)
    self.press(-1)
    self.cancel()
    self.assertEqual(self.log[-1], 10)
    self.v = 14.0
    self.assertEqual(self.press(1), 10)
    self.cancel()
    self.v = 33.0
    self.assertEqual(self.press(-1), 33)
    self.cancel()
    self.v = 0.0
    self.assertEqual(self.press(-1), 20)

  def test_set_with_the_gas_on(self):
    self.v = 10.0
    self.run_for(1.0)
    self.press(-1)
    self.v, self.gas = 16.0, True
    self.assertEqual(self.press(-1), 16)
    self.v = 12.0
    self.assertEqual(self.press(-1), 15)
    self.v = 28.0
    self.assertEqual(self.press(-1), 28)
    self.assertFalse(self.low.own)

  def test_set_just_after_the_gas(self):
    for start in (20.0, 12.0):
      for wait in (0.05, 0.3, 0.65):
        for v in (35.0, 17.0):
          with self.subTest(start=start, wait=wait, v=v):
            self.setUp()
            self.v = start
            self.run_for(1.0)
            self.press(-1)
            self.v, self.gas = v, True
            self.run_for(2.0)
            self.gas = False
            self.run_for(wait)
            self.assertEqual(self.press(-1), 15 if start > v else round(v))

  def test_main_off_forgets_it(self):
    self.v = 10.0
    self.run_for(1.0)
    self.press(-1)
    self.available, self.camera.engaged = False, False
    self.assertEqual(self.run_for(0.5), 20)
    self.available = True
    self.run_for(1.0)
    self.assertFalse(self.low.own)

  def test_forgotten_with_the_cars(self):
    self.v = 17.0
    self.run_for(1.0)
    self.press(-1)
    self.camera.engaged, self.camera.number = False, 0
    self.assertEqual(self.run_for(1.0), 0)
    self.v = 51.0
    self.assertEqual(self.press(1), 51)  # RES with none stored takes the present speed
    self.camera.engaged, self.camera.number = False, 0
    self.run_for(1.0)
    self.v = 13.0
    self.assertEqual(self.press(1), 13)

  def test_held_to_switch_on_is_not_a_tap(self):
    self.v = 14.0
    self.run_for(1.0)
    self.assertEqual(self.press(-1, 0.3), 14)
    self.cancel()
    self.assertEqual(self.press(-1, 1.5), 14)

  def _car(self, alpha_long, units, openpilots=0.0):
    """openpilots: the set speed it says it drives by, m/s"""
    ci, self.buttons = make_car(alpha_long=alpha_long), []
    CP, packer = ci.CP, CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    camera, out = CameraSetSpeed(), None
    for i in range(400):
      button = -1 if 100 <= i < 110 or 250 <= i < 260 else 0
      sent = camera.step(button, 12.0, False)
      c = {"COUNTER": i % 16}
      msgs = [packer.make_can_msg("Cruise_Buttons", CanBus.main, c | {"Set": button < 0, "Resume": button > 0}),
              packer.make_can_msg("ES_Distance", CanBus.camera, c | {"Cruise_Set": button < 0, "Cruise_Resume": button > 0}),
              packer.make_can_msg("CruiseControl", CanBus.main, c | {"Cruise_On": 1, "Cruise_Activated": camera.engaged}),
              packer.make_can_msg("Dashlights", CanBus.main, c | {"UNITS": units}),
              packer.make_can_msg("Wheel_Speeds", CanBus.main, c | dict.fromkeys(("FL", "FR", "RL", "RR"), 12.0 * 1.60934)),
              packer.make_can_msg("ES_DashStatus", CanBus.camera, c | {"Cruise_Set_Speed": sent, "Cruise_On": 1})]
      out = ci.update([(int(i * DT_CTRL * 1e9), msgs)])
      self.buttons += [(i, b.pressed, b.type) for b in out.buttonEvents]
    parser = CANParser(DBC[CP.carFingerprint][Bus.pt], [("ES_DashStatus", 10)], CanBus.main)
    CC = structs.CarControl()
    CC.enabled = CC.longActive = True
    CC.hudControl.setSpeed = openpilots
    for i in range(20):
      _, can_sends = ci.apply(CC.as_reader(), i)
      parser.update([(i, can_sends)])
    return out.cruiseState.speed * 2.23694, parser.vl["ES_DashStatus"]["Cruise_Set_Speed"], sent

  def test_the_planner_and_the_cluster_get_it(self):
    speed, shown, sent = self._car(True, 1)
    self.assertAlmostEqual(speed, 10.0, delta=0.05)  # SET at 12, one tap down
    self.assertEqual((shown, sent), (10, 20))

  def test_the_cluster_shows_what_openpilot_drives_by(self):
    for number in range(5, 91):
      self.assertEqual(self._dash(1, number / 2.2369362920544), number)
    for number in (8, 50, 100, 145):
      self.assertEqual(self._dash(0, number / 3.6), number)
    for none in (0.0, -1 / 3.6, 255 / 3.6):  # openpilot's words for no set speed
      self.assertEqual(self._dash(1, none), 35)
    self.assertEqual(self._car(True, 1, openpilots=55 / 2.2369362920544)[1], 55)

  @staticmethod
  def _dash(units, openpilots):
    CC, CS = structs.CarControl(), CarState(make_car().CP)
    CC.hudControl.setSpeed, CS.mph, CS.set_speed = openpilots, units == 1, 35
    return get_dash_set_speed(CC, CS)

  def test_openpilot_hears_of_the_buttons(self):
    SET = structs.CarState.ButtonEvent.Type.decelCruise
    for units in (0, 1):
      self._car(True, units)
      self.assertEqual(self.buttons, [(100, True, SET), (110, False, SET), (250, True, SET), (260, False, SET)])
    self._car(False, 1)
    self.assertEqual(self.buttons, [])

  def test_the_cancel_button(self):
    """As recorded: down, cruise off 0.03 s later, up after 0.2 s"""
    ci, packer, seen = make_car(), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt]), []
    self.assertEqual(packer.make_can_msg("Cruise_Buttons", CanBus.main, {"Cancel": 1})[1][5], 0b1000 << 2)
    for i in range(60):
      c = {"COUNTER": i % 16}
      msgs = [packer.make_can_msg("Cruise_Buttons", CanBus.main, c | {"Cancel": 20 <= i < 40}),
              packer.make_can_msg("CruiseControl", CanBus.main, c | {"Cruise_On": 1, "Cruise_Activated": i < 23})]
      cs = ci.update([(int((i + 1) * DT_CTRL * 1e9), msgs)])
      seen += [(i, b.pressed, b.type, cs.cruiseState.enabled) for b in cs.buttonEvents]
    CANCEL = structs.CarState.ButtonEvent.Type.cancel
    self.assertEqual(seen, [(20, True, CANCEL, True), (40, False, CANCEL, False)])

  def test_stock_cruise_and_metric_are_as_before(self):
    speed, _, _ = self._car(False, 1)
    self.assertAlmostEqual(speed, 20.0, delta=0.05)
    speed, shown, _ = self._car(True, 0)
    self.assertAlmostEqual(speed, 20 / 1.60934, delta=0.05)
    self.assertEqual(shown, 20)


class TestCruiseTaps(unittest.TestCase):
  """The car's own set speed is taken up with taps on RES that openpilot makes"""
  def setUp(self):
    self.taps, self.number, self.engaged, self.answers = CruiseTaps(), 35, True, True
    self.down = 0

  def run_for(self, frames: int, wanted: int, asked=False, stop=False, moving=True) -> list[dict]:
    """20 Hz. The car counts a tap as RES comes up"""
    out = []
    for _ in range(frames):
      sent = self.taps.update(wanted, self.number, self.engaged, moving, asked, stop)
      res = sent.get("Cruise_Resume", int(asked))
      if self.down and not res and self.answers and self.engaged:
        self.number = min((self.number // 5 + 1) * 5, HIGHEST)
      self.down = res
      out.append(sent)
    return out

  def test_how_many(self):
    for number, wanted, n in ((35, 55, 4), (35, 35, 0), (55, 40, 0), (42, 43, 1), (42, 45, 1), (42, 46, 2), (20, 90, 14), (88, 97, 1), (90, 97, 0)):
      self.assertEqual(taps_needed(number, wanted), n, (number, wanted))

  def test_up_to_what_is_needed(self):
    out = self.run_for(60, 52)
    res = [d["Cruise_Resume"] for d in out]
    self.assertEqual(self.number, 55)
    self.assertEqual(res[:ENGAGED_FRAMES - 1], [0] * (ENGAGED_FRAMES - 1), "the number is there by then")
    first = res.index(1)
    self.assertEqual(res[first:first + 4 * 2 * TAP_FRAMES], ([1] * TAP_FRAMES + [0] * TAP_FRAMES) * 4)
    self.assertEqual(sum(res), 4 * TAP_FRAMES)
    self.assertTrue(all(d["Cruise_Set"] == 0 for d in out))

  def test_nothing_without_a_number_of_openpilots(self):
    self.assertEqual(self.run_for(60, 0), [{}] * 60, "the driver's presses go through")
    self.engaged = False
    self.assertEqual(self.run_for(60, 55), [{}] * 60, "and with cruise off")

  def test_the_drivers_presses_stay_out(self):
    out = self.run_for(30, 35, asked=True)
    self.assertTrue(all(d == {"Cruise_Set": 0, "Cruise_Resume": 0} for d in out))
    self.assertEqual(self.number, 35)

  def test_it_waits_for_the_driver(self):
    self.run_for(40, 35)
    self.run_for(3, 60)  # in the middle
    self.assertFalse(any(d["Cruise_Resume"] for d in self.run_for(20, 60, stop=True)))
    self.assertFalse(any(d["Cruise_Resume"] for d in self.run_for(QUIET_FRAMES - 1, 60)))
    self.run_for(60, 60)
    self.assertEqual(self.number, 60)
    self.run_for(20, 65, asked=True)
    self.assertEqual(self.number, 65, "a button that is held doesn't wait")
    self.number = 35
    self.assertFalse(any(d["Cruise_Resume"] for d in self.run_for(60, 60, moving=False)), "standing")

  def test_a_tap_that_got_lost(self):
    self.run_for(40, 35)
    self.answers = False
    self.run_for(2 * TAP_FRAMES + 1, 45)
    self.answers = True
    self.run_for(60, 45)
    self.assertEqual(self.number, 45)
    self.assertFalse(self.taps.failed)

  def test_a_car_that_does_not_answer(self):
    self.answers = False
    out = self.run_for(200, 45)
    self.assertTrue(self.taps.failed)
    self.assertEqual(sum(d.get("Cruise_Resume", 0) for d in out), TRIES * 2 * TAP_FRAMES)
    self.assertEqual(out[-1], {}, "from then on it is the driver's")
    self.assertLess(TRIES * (4 * TAP_FRAMES + ANSWER_FRAMES), 60, "after 3 s at most")

  def test_cruise_that_comes_on_because_of_a_tap(self):
    for gone in range(1, 2 * TAP_FRAMES):
      self.taps, self.engaged, self.number = CruiseTaps(), True, 35
      self.run_for(40, 35)
      self.run_for(gone, 60)
      self.engaged = False  # cancel, a moment before openpilot could know
      self.run_for(2, 60, stop=True)
      self.engaged = True
      out = self.run_for(3, 60)
      self.assertTrue(all(d == {"Cruise_Set": 0, "Cruise_Resume": 0, "Cruise_Cancel": 1} for d in out), gone)
      self.engaged = False
      self.assertEqual(self.run_for(5, 60), [{}] * 5)
      self.engaged = True  # the driver, later
      self.assertFalse(any(d.get("Cruise_Cancel") for d in self.run_for(1, 60, asked=True) + self.run_for(40, 60)))

  def test_the_driver_may_switch_it_on_right_after(self):
    self.run_for(40, 35)
    self.run_for(1, 60)
    self.engaged = False
    self.run_for(1, 60, stop=True)
    self.run_for(2, 60, asked=True)
    self.engaged = True
    self.assertFalse(any(d.get("Cruise_Cancel") for d in self.run_for(40, 60)))

  def test_the_set_speed_is_the_engine_computers(self):
    """The camera counts the presses that the car doesn't get"""
    ci, packer = make_car(), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    for engine, camera, expected in ((35, 60, 35), (60, 35, 60), (0, 40, 40)):
      for i in range(80):
        c = {"COUNTER": i % 16}
        out = ci.update([(int((i + 1) * DT_CTRL * 1e9), [
          packer.make_can_msg("CruiseControl", CanBus.main, c | {"Cruise_On": 1, "Cruise_Activated": 1}),
          packer.make_can_msg("Cruise_Status", CanBus.main, c | {"Cruise_Set_Speed": 512 + engine}),
          packer.make_can_msg("Dashlights", CanBus.main, c | {"UNITS": 1}),
          packer.make_can_msg("ES_DashStatus", CanBus.camera, c | {"Cruise_Set_Speed": camera, "Cruise_On": 1})])])
      self.assertAlmostEqual(out.cruiseState.speed * 2.23694, expected, delta=0.05)

  def test_no_tap_together_with_openpilots_cancel(self):
    ci = make_car()
    ci.CS.out = structs.CarState(cruiseState=structs.CarState.CruiseState(enabled=True, available=True), vEgo=20.0)
    ci.CS.engine_set_speed, ci.CS.wanted_set_speed = 35, 60
    ci.CS.es_distance_msg = dict.fromkeys(("Cruise_Set", "Cruise_Resume", "Cruise_Cancel"), 0)
    CC, seen = structs.CarControl(), 0
    for i in range(60):
      CC.cruiseControl.cancel = i >= 11
      res = ci.CC.update_set_speed(CC, ci.CS)["Cruise_Resume"]
      seen += res
      self.assertFalse(res and i >= 11)
    self.assertGreater(seen, 0)

  def test_the_cars_number_as_recorded(self):
    """Another bit is always set next to it: read with it, 25 mph would be 537, and the car could be driven past its number"""
    for dat, number in (("da0a81010020d219", 25), ("5f0000000020d22a", 42), ("5d04e9040020d237", 55), ("2d0195080020d25a", 90), ("43008c0200205200", 0),
                        ("e6056a0200201200", 0)):
      ci = make_car()
      ci.update([(int(1e7), [(0x241, bytes.fromhex(dat), CanBus.main)])])
      self.assertEqual(ci.CS.engine_set_speed, number, dat)

  def test_in_the_car(self):
    """From the camera's message to the one the car gets, and the panda lets it pass"""
    ci, packer = make_car(), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    parser = CANParser(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt], [("ES_Distance", 20)], CanBus.main)
    safety = libsafety_py.libsafety
    safety.set_safety_hooks(structs.CarParams.SafetyModel.subaru, int(SubaruSafetyFlags.LONG))
    safety.init_tests()
    safety.set_controls_allowed(True)
    CC = structs.CarControl()
    CC.enabled = CC.longActive = True
    number, down, got, changes = 42, 0, [], []
    for i in range(700):
      c = {"COUNTER": i % 16}
      button = 300 <= i < 315  # the driver taps SET
      msgs = [packer.make_can_msg("CruiseControl", CanBus.main, c | {"Cruise_On": 1, "Cruise_Activated": 1}),
              packer.make_can_msg("Cruise_Status", CanBus.main, c | {"Cruise_On": 1, "Cruise_Activated": 1, "Cruise_Set_Speed": 512 + number}),
              packer.make_can_msg("Dashlights", CanBus.main, c | {"UNITS": 1}),
              packer.make_can_msg("Wheel_Speeds", CanBus.main, c | dict.fromkeys(("FL", "FR", "RL", "RR"), 60.0)),
              packer.make_can_msg("ES_DashStatus", CanBus.camera, c | {"Cruise_Set_Speed": number, "Cruise_On": 1}),
              packer.make_can_msg("ES_Distance", CanBus.camera, c | {"Cruise_Set": button})]
      ci.update([(int((i + 1) * DT_CTRL * 1e9), msgs)])
      self.assertEqual(ci.CS.engine_set_speed, number)
      ci.CS.wanted_set_speed = 0 if i >= 500 else 53
      if i >= 500:  # without one of openpilot's
        ci.CS.es_distance_msg["Cruise_Set"] = 1
      _, sent = ci.apply(CC.as_reader(), i)
      for addr, dat, bus in sent:
        if addr == 0x221:
          self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          parser.update([(i, [(addr, dat, bus)])])
          msg = parser.vl["ES_Distance"]
          res = int(msg["Cruise_Resume"])
          if down and not res:
            number = (number // 5 + 1) * 5
            changes.append(number)
          down = res
          got.append((i, int(msg["Cruise_Set"])))
    self.assertEqual(changes, [45, 50, 55])
    self.assertFalse(any(s for i, s in got if i < 500))
    self.assertTrue(all(s for i, s in got if i >= 505))


class TestGear(unittest.TestCase):
  """Transmission.Gear: a tap on the paddle (one of the CVT's manual steps for up to 3 s) is a forward gear to drive in,
  not "Gear not D". A step held longer is not."""

  GearShifter = structs.CarState.GearShifter

  @staticmethod
  def read(frames):
    rig = GuardRig()
    rig.ci.update([])  # the parser takes a message up at its first read
    out = []
    for frame in frames:
      rig.nanos += int(DT_CTRL * 1e9)
      cs = rig.ci.update([(rig.nanos, [frame])])
      out.append(cs.gearShifter)
    return out

  def gear(self, value):
    packer = CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    return self.read([packer.make_can_msg("Transmission", CanBus.main, {"Gear": value, "COUNTER": i}) for i in range(3)])[-1]

  def test_lever_positions(self):
    G = self.GearShifter
    for value, gear in ((2, G.neutral), (3, G.reverse), (4, G.park), (121, G.drive)):
      self.assertEqual(self.gear(value), gear, value)

  def test_manual_steps(self):
    for value in (129, 137, 145, 153, 161, 169, 177, 185, 193):
      self.assertEqual(self.gear(value), self.GearShifter.drive, value)

  def test_other_values_stay_unknown(self):
    known = {2, 3, 4, 121, 129, 137, 145, 153, 161, 169, 177, 185, 193}
    for value in set(range(256)) - known:
      self.assertEqual(self.gear(value), self.GearShifter.unknown, value)

  def test_logged_paddle_tap(self):
    # at 49 mph: D, 5th for 1.7 s, 4th for 60 ms, back to D (frames as recorded)
    G = self.GearShifter
    frames = ("b6 44 21 79 40 00 07 49", "70 41 20 a9 4c 7e 07 4d", "e2 4f 2c a1 4c de 09 4b", "9e 45 2c 79 40 d8 09 4b")
    self.assertEqual(self.read([(0x48, bytes.fromhex(h), CanBus.main) for h in frames]), [G.drive] * 4)

  def steps(self, *runs):
    packer = CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    values = [value for value, frames in runs for _ in range(frames)]
    return self.read([packer.make_can_msg("Transmission", CanBus.main, {"Gear": v, "COUNTER": i % 16}) for i, v in enumerate(values)])

  def test_held_step_is_not_drivable(self):
    G = self.GearShifter
    gears = self.steps((121, 5), (169, 700), (121, 5))
    self.assertEqual(gears[5:5 + MANUAL_GEAR_FRAMES], [G.drive] * MANUAL_GEAR_FRAMES)
    self.assertEqual(gears[5 + MANUAL_GEAR_FRAMES:705], [G.unknown] * (700 - MANUAL_GEAR_FRAMES))
    self.assertEqual(gears[705:], [G.drive] * 5)

  def test_more_downshifts_do_not_extend_it(self):
    gears = self.steps((169, 200), (161, 200), (153, 200))
    self.assertEqual(gears.count(self.GearShifter.drive), MANUAL_GEAR_FRAMES)

  def test_next_tap_starts_over(self):
    gears = self.steps((169, 400), (121, 1), (169, 200))
    self.assertEqual(gears[401:], [self.GearShifter.drive] * 200)


class SteerRig:
  """The steering half of the controller, one 50 Hz steering frame at a time, with the panda's own checks on every frame it sends."""
  def __init__(self, platform=CAR.SUBARU_IMPREZA_2020):
    self.ci = make_car(platform)
    self.ci.update([])
    self.steer_max = CarControllerParams(self.ci.CP).STEER_MAX
    self.packer = CANPacker(DBC[platform][Bus.pt])
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(structs.CarParams.SafetyModel.subaru, int(SubaruSafetyFlags.LONG | SubaruSafetyFlags.STEERING_ALONE))
    self.safety.init_tests()
    for name, values in (("CruiseControl", {"Cruise_On": 1}), ("Wheel_Speeds", {}), ("Brake_Status", {}), ("Throttle", {})):
      self.hear(name, values)
    self.nanos = 0
    self.last_angle = 0.0
    self.torque = 0
    self.jitter = None  # a random.Random: the panda sees each frame up to 5 ms early or late
    self.alone = False  # with cruise off
    for _ in range(5):  # as on the car: steering frames go out before it is on
      self.step(0.0, lat_active=False)

  def hear(self, name, values):
    addr, dat, bus = self.packer.make_can_msg(name, CanBus.main, values)
    self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))

  def step(self, angle, torque=1.0, driver=0.0, lat_active=True):
    """-> (torque, request, whether the panda let it through)"""
    CS = structs.CarState()
    CS.vEgo = CS.vEgoRaw = 5.0
    CS.steeringAngleDeg, CS.steeringTorque = angle, driver
    CS.steeringRateDeg = (angle - self.last_angle) * 50
    self.last_angle = angle
    self.ci.CS.out = CS
    CC = structs.CarControl()
    CC.enabled = CC.latActive = lat_active
    CC.actuators.torque = torque
    out = None
    for _ in range(2):  # the controller steers on every other frame
      self.safety.set_timer(100_000 + self.nanos // 1000 + (self.jitter.randint(-5000, 5000) if self.jitter else 0))
      self.hear("Steering_Torque", {"Steer_Torque_Sensor": driver})
      self.safety.set_controls_allowed(lat_active and not self.alone)
      self.safety.safety_heartbeat_steering(lat_active and self.alone)
      actuators, can_sends = self.ci.apply(CC.as_reader(), self.nanos)
      self.nanos += int(DT_CTRL * 1e9)
      for addr, dat, bus in can_sends:
        if addr == 0x122:
          raw = dat[2] | (dat[3] & 0x1F) << 8
          self.torque = -(raw - 0x2000 if raw & 0x1000 else raw)
          out = self.torque, bool(dat[3] & 0x20), bool(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          assert abs(actuators.torque * self.steer_max - self.torque) < 1
    return out


class TestLaneKeepButton(unittest.TestCase):
  """The camera's own lane keeping goes on and off with it: LKAS_Dash_State, 0 = off"""

  @staticmethod
  def presses(*runs):
    """runs: (LKAS_Dash_State, whether the camera has switched itself off, seconds)"""
    button, frame, out = LaneKeepButton(), 0, []
    for state, camera_off, seconds in runs:
      for _ in range(round(seconds / DT_CTRL)):
        if button.update(state, camera_off, True):
          out.append(round(frame * DT_CTRL, 2))
        frame += 1
    return out

  def test_every_press_counts_once(self):
    self.assertEqual(self.presses((1, False, 3), (0, False, 2), (1, False, 2)), [3.0, 5.0])
    self.assertEqual(self.presses((0, False, 3), (1, False, 2), (0, False, 2)), [3.0, 5.0])

  def test_the_camera_steering_by_itself_is_none(self):
    self.assertEqual(self.presses((1, False, 3), (2, False, 2), (1, False, 2), (2, False, 2)), [])
    self.assertEqual(self.presses((1, False, 3), (2, False, 2), (0, False, 2)), [5.0])

  def test_the_camera_switching_itself_off_is_none(self):
    self.assertEqual(self.presses((1, False, 3), (0, True, 5), (1, False, 5)), [])
    self.assertEqual(self.presses((1, False, 3), (0, True, 5), (0, False, 0.5), (1, False, 5)), [], "nor its coming back in steps")

  def test_the_start_is_none(self):
    button = LaneKeepButton()
    self.assertFalse(any(button.update(0, False, False) for _ in range(300)))
    self.assertFalse(any(button.update(1, False, True) for _ in range(300)))

  def test_in_the_car(self):
    Type = structs.CarState.ButtonEvent.Type
    for alpha_long in (False, True):
      ci, packer, seen = make_car(alpha_long=alpha_long), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt]), []
      for i in range(600):
        msgs = [packer.make_can_msg("ES_LKAS_State", CanBus.camera, {"LKAS_Dash_State": i < 300, "COUNTER": i % 16}),
                packer.make_can_msg("ES_Distance", CanBus.camera, {"Cruise_Set": 300 <= i < 310, "COUNTER": i % 16}),
                packer.make_can_msg("ES_DashStatus", CanBus.camera, {"Cruise_Soft_Disable": 0, "COUNTER": i % 16})]
        cs = ci.update([(int((i + 1) * DT_CTRL * 1e9), msgs)])
        seen += [(i, b.pressed, b.type) for b in cs.buttonEvents]
      self.assertEqual(seen, [(300, True, Type.lkas)] + [(300, True, Type.decelCruise), (310, False, Type.decelCruise)] * alpha_long)


class TestThePandaTakesIt(unittest.TestCase):
  """Every frame for gas and brakes, over all speeds and requests, with the speed the panda sees up to a few frames older"""

  def test_gas_and_brakes(self):
    safety, rnd, blocked = libsafety_py.libsafety, random.Random(2), []
    rig, packer = LaunchRig(0.0, lcs_lag=False), CANPacker(DBC[CAR.SUBARU_IMPREZA_2020][Bus.pt])
    safety.set_safety_hooks(structs.CarParams.SafetyModel.subaru, int(SubaruSafetyFlags.LONG))
    safety.init_tests()
    v, speeds, seen = 0.0, [0.0] * 6, set()
    for i in range(30000):
      if i % 150 == 0:
        accel = rnd.choice((-3.5, -3.5, -2.0, -0.5, 0.0, 0.5, 2.0, 2.0))
      v = min(max(v + accel * DT_CTRL * 4, 0.0), 40.0)
      speeds = [*speeds[1:], v]
      if i % 2 == 0:
        kph = speeds[0] * 3.6
        addr, dat, bus = packer.make_can_msg("Wheel_Speeds", CanBus.main, dict.fromkeys(("FL", "FR", "RL", "RR"), kph))
        safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
      safety.set_controls_allowed(True)
      with unittest.mock.patch.object(rig.cp, "update") as sent:
        rig.step(LongCtrlState.pid, accel, v_ego=v)
      for addr, dat, bus in sent.call_args.args[0][0][1]:
        if addr in (0x220, 0x221, 0x222):
          if not safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)):
            blocked.append((i, hex(addr), v, accel))
          seen.add((addr, int.from_bytes(dat[2:4], "little") & 0x1FFF))
    self.assertEqual(blocked, [])
    self.assertTrue({(0x221, 4100), (0x221, 808)} <= seen and max(n for a, n in seen if a == 0x220) > 590, "it went to the limits")

  def test_full_braking_is_what_the_limit_says(self):
    for v_ego, most in ((3.0, 595), (10.0, 566), (22.5, 535), (35.0, 505)):
      rig = LaunchRig(0.0, lcs_lag=False)
      for _ in range(300):
        brake, _ = rig.step(LongCtrlState.pid, P.ACCEL_MIN, v_ego=v_ego)
      self.assertEqual(brake, most)
      self.assertLess(brake / P.BRAKE_GAIN - np.interp(v_ego, P.COAST_BP, P.COAST_V), 3.55)


class TestOnlyThisCar(unittest.TestCase):
  def test_every_other_subaru_is_commas(self):
    for platform in CAR:
      for alpha_long in (False, True):
        ci = make_car(platform, alpha_long)
        ours = platform == CAR.SUBARU_IMPREZA_2020
        with self.subTest(platform=platform, alpha_long=alpha_long):
          self.assertEqual(type(ci.CS) is carstate.CarState, ours)
          self.assertEqual(type(ci.CC) is carcontroller.CarController, ours)
          if not ours:
            self.assertIs(type(ci.CS), CarInterface.CarState)
            self.assertIs(type(ci.CC), CarInterface.CarController)
            self.assertFalse(ci.CP.safetyConfigs[0].safetyParam & (SubaruSafetyFlags.LONG | SubaruSafetyFlags.STEERING_ALONE))
          self.assertEqual(ci.CP.alphaLongitudinalAvailable, ours)
          self.assertEqual(ci.CP.openpilotLongitudinalControl, ours and alpha_long)

  def test_what_this_one_gets(self):
    for alpha_long in (False, True):
      CP = make_car(alpha_long=alpha_long).CP
      self.assertEqual(CP.lateralTuning.which(), "torque")
      self.assertAlmostEqual(CP.lateralTuning.torque.latAccelFactor, 1.9, places=5)
      self.assertAlmostEqual(CP.lateralTuning.torque.friction, 0.16, places=5)
      self.assertEqual(CP.safetyConfigs[0].safetyParam, int(SubaruSafetyFlags.LONG) if alpha_long else 0)
      self.assertEqual(CarInterface.get_pid_accel_limits(CP, 10.0, 20.0), (-3.5, 2.0))
    self.assertEqual(CarInterface.DRIVABLE_GEARS, ())


class TestSteerGuard(unittest.TestCase):
  # 50 Hz, the 0.9 s up to three recorded faults at 24, 18 and 23 mph
  FAULTS = (
    [5.7, 5.3, 4.9, 4.5, 3.9, 3.3, 2.8, 2.3, 1.9, 1.3, 0.9, 0.6, 0.2, -0.2, -0.6, -1.0, -1.3, -1.5, -1.8, -2.0, -2.1, -2.3, -2.6, -2.8, -3.3, -4.0,
     -4.7, -5.4, -6.1, -6.8, -7.4, -7.7, -8.2, -8.5, -8.7, -9.1, -9.5, -10.0, -10.7, -11.5, -12.4, -13.5, -14.5, -15.4, -16.2, -16.7],
    [29.0, 29.5, 30.0, 29.9, 30.0, 30.2, 30.3, 30.3, 30.5, 31.2, 31.5, 31.8, 32.5, 33.2, 33.5, 33.7, 34.1, 34.8, 35.1, 35.5, 36.0, 36.5, 37.2, 37.7,
     38.1, 38.2, 38.3, 38.3, 38.3, 38.3, 38.7, 39.3, 39.7, 40.4, 41.0, 41.8, 42.6, 43.3, 44.0, 44.7, 45.1, 45.7, 46.3, 46.5, 46.9, 47.2],
    [23.0, 23.6, 24.1, 24.5, 25.0, 25.4, 25.9, 26.3, 26.5, 26.8, 27.2, 27.6, 28.0, 28.6, 29.3, 30.1, 30.7, 31.4, 32.1, 32.4, 32.7, 32.7, 32.7, 32.7,
     32.7, 32.7, 32.8, 33.1, 33.3, 33.3, 33.6, 33.8, 34.0, 34.3, 34.6, 35.0, 35.4, 35.9, 36.5, 37.0, 37.6, 38.1, 38.5, 38.8, 39.0, 39.0])

  def test_no_long_way_without_a_cut(self):
    for angles in self.FAULTS:
      rig = SteerRig()
      for _ in range(100):
        rig.step(angles[0])
      since = [angles[0]]
      for angle in angles:
        torque, request, ok = rig.step(angle)
        self.assertTrue(ok)
        self.assertNotEqual(torque, 0, "one frame without the request, the torque stays")
        since = [*since[-MOVE_FRAMES:], angle] if request else []
        if since:
          self.assertLess(max(since) - min(since), 7.0, "where the faults start")

  def test_steady_steering_is_left_alone(self):
    rig = SteerRig()
    for i in range(1000):
      _, request, ok = rig.step(30.0 + 2.5 * math.sin(i / 50 * 2 * math.pi * 0.5))
      self.assertTrue(request and ok)
    self.assertEqual(rig.torque, rig.steer_max)

  def test_cuts_are_single_and_apart(self):
    rig = SteerRig()
    requests = [rig.step(-80.0 + 0.8 * i)[1:] for i in range(200)]  # 40 deg/s
    self.assertTrue(all(ok for _, ok in requests))
    cuts = [i for i, (request, _) in enumerate(requests) if not request]
    self.assertGreater(len(cuts), 15)
    self.assertGreaterEqual(min(b - a for a, b in zip(cuts, cuts[1:], strict=False)), MIN_REQUEST_FRAMES + 1)

  def test_lets_go_past_90(self):
    for side in (1, -1):
      rig = SteerRig()
      for _ in range(100):
        rig.step(side * 60.0, torque=side)
      self.assertEqual(rig.torque, side * rig.steer_max)
      for i in range(200):  # the driver takes it further, 50 deg/s
        angle = side * (70.0 + i)
        torque, request, ok = rig.step(angle, torque=side)
        self.assertTrue(ok)
        if abs(angle) >= ANGLE_OFF:
          self.assertEqual((torque, request), (0, False))
      for i in range(200):  # and back
        angle = side * (270.0 - i)
        torque, request, ok = rig.step(angle, torque=side)
        self.assertTrue(ok)
        if abs(angle) >= ANGLE_ON:
          self.assertEqual((torque, request), (0, False), "no flicker on the way back")
      for _ in range(100):
        rig.step(side * 60.0, torque=side)
      self.assertEqual(rig.torque, side * rig.steer_max, "back by itself")

  def test_outward_torque_fades_inward_does_not(self):
    def limited(torque, angle, rate=0.0):
      guard = SteerGuard(1439)
      for i in range(50):
        guard.update(angle - rate * (49 - i) / 50)
      return guard.limit_torque(torque)
    self.assertEqual([limited(1439, a) for a in (0, 70, 79.5, 89, 120)], [1439, 1439, 719, 0, 0])
    self.assertEqual([limited(-1439, a) for a in (0, -70, -79.5, -89)], [-1439, -1439, -719, 0])
    self.assertEqual([limited(-1439, a) for a in (75, 85, 89)], [-1439] * 3)
    self.assertEqual(limited(100, 80), 100)
    self.assertLess(limited(1439, 60, 60), 1439, "on its way past")
    self.assertEqual(limited(1439, 60, -60), 1439)

  def test_the_wheel_settles_inside(self):
    # hands off, full torque out, a wheel with friction that the tires turn back (balance at 105-250 deg)
    for side in (1, -1):
      for friction, balance, speed in ((100, 250, 60), (200, 150, 60), (350, 150, 30), (100, 105, 120)):
        rig, angle, rate, seen = SteerRig(), 0.0, 0.0, []
        for _ in range(750):
          torque, _, ok = rig.step(angle, torque=side)
          self.assertTrue(ok)
          for _ in range(4):
            spare = torque - (1439 - friction) * angle / balance
            if abs(rate) > 0.5 or abs(spare) > friction:
              spare -= math.copysign(friction, rate if abs(rate) > 0.5 else spare)
              rate += (spare * speed / 500 - rate) / 0.12 / 200
            else:
              rate = 0.0
            angle += rate / 200
          seen.append(angle * side)
        self.assertTrue(70.0 < seen[-1] < ANGLE_OFF, (friction, balance, speed, seen[-1]))
        self.assertLess(max(seen[-300:]) - min(seen[-300:]), 4.0, "no hunting")
        self.assertLess(max(seen), 91.0)

  def test_the_panda_takes_every_frame(self):
    rnd = random.Random(1)
    for run in range(12):
      rig, angle, rate, lat = SteerRig(), 0.0, 0.0, True
      rig.jitter = rnd if run % 2 else None
      rig.alone = run % 3 == 0
      for i in range(1500):
        if i % 40 == 0:
          rate, driver, torque = rnd.choice((0, 5, 13, 25, 26, 40, 90, 300)) * rnd.choice((1, -1)), rnd.choice((0, 0, 40, 90, 200)), rnd.uniform(-1, 1)
          driver *= rnd.choice((1, -1))
          lat = rnd.random() > 0.1
        angle = max(-450.0, min(450.0, angle + rate / 50 + rnd.uniform(-0.2, 0.2)))
        rate = -rate if abs(angle) >= 450.0 else rate
        torque_sent, request, ok = rig.step(angle, torque, driver, lat)
        self.assertTrue(ok, (i, angle, rate, driver, torque_sent, request))
        self.assertFalse(request and abs(angle) >= ANGLE_OFF)

  def test_a_missing_angle(self):
    guard = SteerGuard(1439)
    for a in (float("nan"), 80.0, float("nan"), 80.0):
      guard.update(a)
      guard.limit_torque(1439)
    self.assertEqual((guard.angle, guard.rate), (80.0, 0.0))

  def test_other_cars_keep_theirs(self):
    rig = SteerRig(CAR.SUBARU_IMPREZA)  # no known limit on its rate either
    self.assertFalse(hasattr(rig.ci.CC, "steer_guard"))
    for i in range(200):
      torque, request, ok = rig.step(1.0 * i)
    self.assertTrue(request and ok and torque == rig.steer_max)


if __name__ == "__main__":
  unittest.main()
