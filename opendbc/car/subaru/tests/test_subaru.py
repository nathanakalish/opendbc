import math
import unittest

from opendbc.can import CANParser
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.subaru.carcontroller import LAUNCH_ACCEL_MAX
from opendbc.car.subaru.carstate import CarState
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
    self.cp = CANParser(DBC[CP.carFingerprint][Bus.pt], [("ES_Brake", 20), ("ES_Distance", 20)], CanBus.main)
    self.accel_long = ACCELERATION_DUE_TO_GRAVITY * math.sin(math.atan(grade_pct / 100))
    self.nanos = 0
    self.lcs_lag = lcs_lag
    self.lcs_last = LongCtrlState.off

  @property
  def cc(self):
    return self.ci.CC

  def step(self, lcs, accel, v_ego=0.0, brake_pressed=False, long_active=True):
    CS = structs.CarState()
    CS.vEgo = v_ego
    CS.vEgoRaw = v_ego
    CS.standstill = v_ego == 0.0
    CS.brakePressed = brake_pressed
    self.ci.CS.out = CS
    assert isinstance(self.ci.CS, CarState)
    self.ci.CS.accel_long = self.accel_long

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
