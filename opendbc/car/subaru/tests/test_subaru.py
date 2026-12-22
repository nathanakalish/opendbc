import math
import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.subaru.carcontroller import (ACCEL_RATE_LIMIT, BRAKE_ONSET_OVERRIDE_FRAMES, BRAKE_ONSET_RATE, BRAKE_ONSET_RATE_OVERRIDE,
                                              LAUNCH_ACCEL_MAX, LONG_KP, LONG_KP_DELAY_S, LONG_KP_MAX)
from opendbc.car.subaru.carstate import BRAKE_CHECK_FRAMES, BRAKE_CHECK_MIN, CarState
from opendbc.car.subaru.fingerprints import FW_VERSIONS
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC, CanBus, CarControllerParams

LongCtrlState = structs.CarControl.Actuators.LongControlState


class TestSubaruFingerprint(unittest.TestCase):
  def test_fw_version_format(self):
    for platform, fws_per_ecu in FW_VERSIONS.items():
      for (ecu, _, _), fws in fws_per_ecu.items():
        fw_size = len(fws[0])
        for fw in fws:
          assert len(fw) == fw_size, f"{platform} {ecu}: {len(fw)} {fw_size}"


class LaunchRig:
  """The openpilot-longitudinal controller of a Crosstrek standing on a grade, driven frame by frame with the
  longControlState and request controlsd would send, and read back through the frames it puts on the bus.

  controlsd copies LongControl's state into CarControl before it runs LongControl's update, so by default each state
  reaches the controller one frame after the request it goes with, as on the car."""

  def __init__(self, grade_pct, lcs_lag=True):
    fingerprint = gen_empty_fingerprint()
    CP = CarInterface.get_params(CAR.SUBARU_IMPREZA_2020, fingerprint, [], alpha_long=True, is_release=False, docs=False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.SUBARU_IMPREZA_2020, fingerprint, [], alpha_long=True, is_release_sp=False, docs=False)
    assert CP.openpilotLongitudinalControl
    self.ci = CarInterface(CP, CP_SP)
    self.ci.update([])  # the camera's message copies the ES builders forward
    self.cp = CANParser(DBC[CP.carFingerprint][Bus.pt], [("ES_Brake", 20), ("ES_Distance", 20), ("ES_Status", 20)],
                        CanBus.main)
    self.accel_long = ACCELERATION_DUE_TO_GRAVITY * math.sin(math.atan(grade_pct / 100))
    self.nanos = 0
    self.lcs_lag = lcs_lag
    self.lcs_last = LongCtrlState.off

  @property
  def cc(self):
    return self.ci.CC

  def step(self, lcs, accel, v_ego=0.0, brake_pressed=False, long_active=True, a_ego=None):
    """a_ego: the car's measured acceleration. Moving, it defaults to the request (the car delivers what is asked, so the
    proportional correction stays out of the way); at a standstill, 0. The accelerometer reads it plus the grade."""
    CS = structs.CarState()
    CS.vEgo = v_ego
    CS.vEgoRaw = v_ego
    CS.standstill = v_ego == 0.0
    CS.brakePressed = brake_pressed
    CS.aEgo = (accel if v_ego > 0.0 else 0.0) if a_ego is None else a_ego
    self.ci.CS.out = CS
    assert isinstance(self.ci.CS, CarState)
    self.ci.CS.accel_long = self.accel_long + CS.aEgo

    CC = structs.CarControl()
    CC.enabled = long_active
    CC.latActive = long_active
    CC.longActive = long_active
    CC.actuators.accel = accel
    CC.actuators.longControlState = self.lcs_last if self.lcs_lag else lcs
    self.lcs_last = lcs
    _, can_sends = self.ci.apply(CC.as_reader(), structs.CarControlSP(), self.nanos)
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
    assert self.cc.hold_latched
    return out

  def go(self, frames, accel=0.4):
    return [self.step(LongCtrlState.pid, accel) for _ in range(frames)]

  def stop_flag(self, frames, **kwargs):
    return [self.step(LongCtrlState.stopping, -0.01 * (i + 1), **kwargs) for i in range(frames)]


class TestSubaruLaunchCommit(unittest.TestCase):
  """A go from a latched hold keeps launching through a brief return of the planner's stop flag (route 101)."""

  def test_launch_carried_through_stop_flag(self):
    for grade_pct in (0.0, 6.0, -4.0):
      for lcs_lag in (True, False):
        with self.subTest(grade_pct=grade_pct, lcs_lag=lcs_lag):
          rig = LaunchRig(grade_pct, lcs_lag)
          brake, _ = rig.hold()
          assert brake >= rig.cc.p.HOLD_BRAKE * 0.95
          launch = rig.go(80)
          flag = rig.stop_flag(30)
          after = rig.go(20)
          assert not rig.cc.hold_latched
          # the go's own request is held through the flag, so nothing on the bus changes: no hold, no shut throttle,
          # and downhill no more brake or less than the go asked for
          assert all(out == launch[-1] for out in flag + after)
          assert launch[-1][0] < rig.cc.p.HOLD_BRAKE / 4
          if grade_pct >= 0:
            assert launch[-1][1] > CarControllerParams.THROTTLE_INACTIVE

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
    assert rig.cc.hold_latched
    assert rig.cc.launch_frames == 0
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN
    assert out[-1][0] >= rig.cc.p.HOLD_BRAKE

  def test_go_past_debounce_is_committed(self):
    rig = LaunchRig(6.0)
    rig.hold()
    launch = rig.go(20)
    out = rig.stop_flag(50)
    assert not rig.cc.hold_latched
    assert rig.cc.launch_frames > 0
    assert out[-1][0] == 0 and out[-1][1] > CarControllerParams.THROTTLE_INACTIVE
    assert out[-1][1] >= launch[-1][1] - 50  # the rate limiter is still bringing the go's request in

  def test_commit_times_out(self):
    # a car that does not move off within 2 s of the go is held again
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    out = rig.stop_flag(400)
    assert all(b == 0 and t > CarControllerParams.THROTTLE_INACTIVE for b, t in out[:150])
    assert any(b >= rig.cc.p.HOLD_BRAKE * 0.5 for b, _ in out[150:250])
    assert rig.cc.hold_latched
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN
    assert out[-1][0] >= rig.cc.p.HOLD_BRAKE

  def test_moving_off_ends_commit(self):
    # at VEGO_STOPPING the planner's own flags clear, so a later stop is a real one
    rig = LaunchRig(0.0)
    rig.hold()
    rig.go(40)
    rig.step(LongCtrlState.pid, 0.4, v_ego=0.35)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(50, v_ego=0.2)
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN
    assert out[-1][0] > 0

  def test_stopping_state_past_vego_stopping(self):
    # the model's flag can outlast VEGO_STOPPING by 0.16 s (4:34:21.5 PM): the commit has ended, and the controller
    # follows LongControl's stopping ramp as a request, as without the commit, without the hold
    rig = LaunchRig(0.0)
    rig.hold()
    launch = rig.go(80)
    out = [rig.step(LongCtrlState.stopping, -0.01 * (i + 1), v_ego=0.0 if i < 10 else 0.31) for i in range(26)]
    assert all(o == launch[-1] for o in out[:10])
    assert rig.cc.launch_frames == 0
    assert not rig.cc.hold_latched and rig.cc.stop_hold == 0.0
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN
    assert 0 < out[-1][0] < rig.cc.p.HOLD_BRAKE

  def test_brake_press_ends_commit(self):
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    out = rig.stop_flag(50, brake_pressed=True)
    assert rig.cc.launch_frames == 0
    assert rig.cc.hold_latched
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN

  def test_disengage_ends_commit(self):
    rig = LaunchRig(6.0)
    rig.hold()
    rig.go(40)
    rig.step(LongCtrlState.off, 0.0, long_active=False)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(100)
    assert rig.cc.hold_latched
    assert out[-1][1] == CarControllerParams.THROTTLE_MIN

  def test_commit_after_override_resume(self):
    # within a second of an override at a standstill a negative request latches the hold; the stop flag during a commit
    # is not one
    rig = LaunchRig(6.0)
    rig.hold()
    rig.step(LongCtrlState.off, 0.0, long_active=False)
    for i in range(20):
      rig.step(LongCtrlState.stopping, max(-0.01 * (i + 1), rig.ci.CP.stopAccel))
    assert rig.cc.hold_latched and rig.cc.resume_frames > 0
    launch = rig.go(40)
    flag = rig.stop_flag(20)
    assert rig.cc.resume_frames > 0
    assert not rig.cc.hold_latched
    assert all(out == launch[-1] for out in flag)

  def test_no_commit_without_go(self):
    # a stopped lead close ahead: the planner never asks to go, and the hold stays
    rig = LaunchRig(0.0)
    rig.hold(1000)
    assert rig.cc.launch_frames == 0
    out = rig.stop_flag(200)
    assert rig.cc.launch_frames == 0
    assert all(b >= rig.cc.p.HOLD_BRAKE and t == CarControllerParams.THROTTLE_MIN for b, t in out)


class TestSubaruLongCorrection(unittest.TestCase):
  """12-21: a proportional correction against the request from LONG_KP_DELAY_S ago (openpilot's PID is integral-only)."""
  DELAY = round(LONG_KP_DELAY_S / DT_CTRL)

  def drive(self, frames, accel, a_ego, v_ego=15.0, lcs=LongCtrlState.pid, rig=None):
    rig = rig or LaunchRig(0.0, lcs_lag=False)
    for i in range(frames):
      out = rig.step(lcs, accel(i) if callable(accel) else accel, v_ego=v_ego,
                     a_ego=a_ego(i) if callable(a_ego) else a_ego)
    return rig, out

  def test_corrects_a_lasting_shortfall(self):
    rig, (_, thr) = self.drive(200, 0.8, 0.3)
    self.assertAlmostEqual(rig.cc.long_corr, LONG_KP * 0.5, places=4)
    _, (_, thr_ok) = self.drive(200, 0.8, 0.8)
    self.assertGreater(thr, thr_ok)

  def test_trims_an_overshoot(self):
    rig, _ = self.drive(200, 0.5, 0.9)
    self.assertAlmostEqual(rig.cc.long_corr, LONG_KP * -0.4, places=4)

  def test_leaves_the_cars_own_lag_alone(self):
    # the request steps to 0.8 and reaches the car through ACCEL_RATE_LIMIT (0.04 a frame); the car follows that
    # ramp LONG_KP_DELAY_S later, as it does on the road: the correction stays out of it
    worst = 0.0
    rig = LaunchRig(0.0, lcs_lag=False)
    for i in range(300):
      rig.step(LongCtrlState.pid, 0.0 if i < 50 else 0.8, v_ego=15.0,
               a_ego=min(max((i - 50 - self.DELAY) * 0.04, 0.0), 0.8))
      worst = max(worst, abs(rig.cc.long_corr))
    self.assertLess(worst, 0.02)
    self.assertAlmostEqual(rig.cc.long_corr, 0.0, places=6)

  def test_clipped(self):
    rig, _ = self.drive(300, 1.0, -1.0)
    self.assertAlmostEqual(rig.cc.long_corr, LONG_KP_MAX, places=4)
    self.assertLessEqual(rig.cc.long_corr, LONG_KP_MAX)
    rig, _ = self.drive(300, 0.1, 1.5)
    self.assertAlmostEqual(rig.cc.long_corr, -LONG_KP_MAX, places=4)

  def test_off_while_braking(self):
    for a_ego in (0.0, -2.0):
      with self.subTest(a_ego=a_ego):
        rig, _ = self.drive(300, -1.0, a_ego)
        self.assertAlmostEqual(rig.cc.long_corr, 0.0, places=6)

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
    self.assertEqual(rig.cc.long_corr, 0.0)
    rig, _ = self.drive(200, -0.8, 0.0, v_ego=5.0, lcs=LongCtrlState.stopping)
    self.assertEqual(rig.cc.long_corr, 0.0)

  def test_waits_for_a_full_history_after_engaging(self):
    rig, _ = self.drive(200, 0.8, 0.3)
    rig.step(LongCtrlState.off, 0.0, v_ego=15.0, long_active=False)
    self.assertEqual(len(rig.cc.accel_hist), 0)
    for _ in range(self.DELAY):
      rig.step(LongCtrlState.pid, 0.8, v_ego=15.0, a_ego=0.3)
      self.assertEqual(rig.cc.long_corr, 0.0)
    for _ in range(250):
      rig.step(LongCtrlState.pid, 0.8, v_ego=15.0, a_ego=0.3)
    self.assertAlmostEqual(rig.cc.long_corr, LONG_KP * 0.5, places=4)


class TestSubaruBrakeOnset(unittest.TestCase):
  """12-21: the brake comes on more gently, most of all after the driver's gas; firm requests keep the full rate."""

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
    self.assertAlmostEqual(self.frames_to(self.after_override(), -1.5) * DT_CTRL, 1.5 / BRAKE_ONSET_RATE_OVERRIDE, delta=0.02)

  def test_while_engaged(self):
    rig = self.after_override(BRAKE_ONSET_OVERRIDE_FRAMES)
    self.assertAlmostEqual(self.frames_to(rig, -1.5) * DT_CTRL, 1.5 / BRAKE_ONSET_RATE, delta=0.02)

  def test_firm_braking_is_as_quick_as_before(self):
    for accel in (-2.6, -3.5):
      with self.subTest(accel=accel):
        self.assertAlmostEqual(self.frames_to(self.after_override(), accel), -accel / ACCEL_RATE_LIMIT, delta=1.01)

  def test_throttle_still_drops_and_brake_still_releases_at_the_backstop(self):
    rig = self.after_override(BRAKE_ONSET_OVERRIDE_FRAMES)
    self.frames_to(rig, 1.2)
    rig.step(LongCtrlState.pid, -1.0, v_ego=15.0)
    self.assertAlmostEqual(rig.cc.accel_last, 1.2 - ACCEL_RATE_LIMIT, places=6)
    self.frames_to(rig, -1.0)
    rig.step(LongCtrlState.pid, 0.0, v_ego=15.0)
    self.assertAlmostEqual(rig.cc.accel_last, -1.0 + ACCEL_RATE_LIMIT, places=6)


class TestSubaruThrottleCeilingAndRatio(unittest.TestCase):
  """12-21: the throttle ceiling refit (mirrored by the panda) and the ratio request's slope by speed."""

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
        self.assertEqual(thr, round(limit))

  def test_ceiling_matches_the_panda(self):
    p = CarControllerParams(LaunchRig(0.0).ci.CP)
    self.assertEqual((p.THROTTLE_MAX_BP, p.THROTTLE_MAX_V), ([0.0, 6.5, 13.5], [2618, 3006, 4100]))

  def test_ratio_slope_by_speed(self):
    for v_ego, raised in ((15.0, False), (20.0, False), (25.0, True), (27.5, True), (33.0, False)):
      with self.subTest(v_ego=v_ego):
        rig, _ = self.settle(v_ego, 0.8)
        old = LaunchRig(0.0, lcs_lag=False)
        old.cc.p.RPM_PER_THROTTLE_V = [0.64] * len(old.cc.p.RPM_PER_THROTTLE_V)
        old, _ = self.settle(v_ego, 0.8, rig=old)
        if raised:
          self.assertGreater(rig.rpm, old.rpm + 50)
        else:
          self.assertEqual(rig.rpm, old.rpm)


class TestSubaruBrakeTaper(unittest.TestCase):
  """Between 5 and 9 m/s the law sends BRAKE_TAPER_V of its counts (route 101 and four October drives delivered moderate
  braking there 1.11-1.18x what was asked). Nothing changes below 4 m/s, from 10 m/s up, or at the floor."""

  @staticmethod
  def settle(v_ego, accel, taper=True, grade_pct=0.0, frames=200):
    rig = LaunchRig(grade_pct, lcs_lag=False)
    if not taper:
      rig.cc.p.BRAKE_TAPER_V = [1.0] * len(rig.cc.p.BRAKE_TAPER_V)
    for _ in range(frames - 1):
      rig.step(LongCtrlState.pid, accel, v_ego=v_ego)
    return rig.step(LongCtrlState.pid, accel, v_ego=v_ego)[0]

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
    floor_blend = CarControllerParams.ACCEL_MIN + 0.5  # FULL_BRAKE_SPAN
    for v_ego in (5.0, 7.0, 9.0):
      with self.subTest(v_ego=v_ego):
        # from the floor's blend down, every count is kept, and the floor itself is untouched
        for accel in (floor_blend, floor_blend - 0.2, CarControllerParams.ACCEL_MIN):
          assert self.settle(v_ego, accel) == self.settle(v_ego, accel, taper=False)
        assert self.settle(v_ego, CarControllerParams.ACCEL_MIN) == CarControllerParams.BRAKE_MAX
        # half way into the fade, half the taper
        base, tapered = self.settle(v_ego, floor_blend + 0.25, taper=False), self.settle(v_ego, floor_blend + 0.25)
        assert abs(tapered - (1 - 0.13 / 2) * base) <= 1.0, (base, tapered)

  def test_hold_unchanged(self):
    rig = LaunchRig(0.0)
    brake, _ = rig.hold()
    assert brake >= rig.cc.p.HOLD_BRAKE * 0.95
    rig_off = LaunchRig(0.0)
    rig_off.cc.p.BRAKE_TAPER_V = [1.0] * len(rig_off.cc.p.BRAKE_TAPER_V)
    assert rig_off.hold() == (brake, _)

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
    fingerprint = gen_empty_fingerprint()
    CP = CarInterface.get_params(CAR.SUBARU_IMPREZA_2020, fingerprint, [], alpha_long=True, is_release=False, docs=False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.SUBARU_IMPREZA_2020, fingerprint, [], alpha_long=True, is_release_sp=False, docs=False)
    assert CP.openpilotLongitudinalControl
    self.ci = CarInterface(CP, CP_SP)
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
    cs, _ = self.ci.update([(self.nanos, msgs)])
    return cs

  def run(self, frames, **kw):
    return [self.frame(**kw).accFaulted for _ in range(frames)]


class TestSubaruBrakeGuard(unittest.TestCase):
  """Drive 10c (12-18): openpilot came back up mid-drive after Force Offroad and the car ignored every brake request
  for the rest of the ignition cycle. Either sign latches accFaulted ("Cruise Fault: Restart the Car")."""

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
    r = GuardRig()     # a cold boot while rolling (000000f0)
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
