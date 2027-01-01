"""A wanted acceleration as what EyeSight would ask the car for: throttle, CVT speed and brake pressure.

The car has no command for an acceleration, so this is a map of the car (tuning.py), plus the slope from its accelerometer, plus a slow correction for what is
still missing. The rest is about moments: coming to a stop and holding it, moving off, taking over from the driver's foot.
"""
import dataclasses
import math
from collections import deque

import numpy as np
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL, rate_limit, structs
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.subaru.impreza_2020.tuning import GasBrake as P

LongCtrlState = structs.CarControl.Actuators.LongControlState

SLOPE_MAX = 1.5  # m/s^2, a backstop against a bad reading. It also trims slopes over about 9 deg
# The slope estimate takes the bumps in the measured acceleration too. A slower one while braking at speed keeps them out of the brakes; stops, holds and
# launches need the quick one
SLOPE_RC = 0.5  # s
SLOPE_RC_BRAKING = 1.0  # s
SLOPE_RC_BRAKING_MIN_SPEED = 8.0  # m/s

# A backstop against steps in the request. Above the planner's own jerk, so it shapes nothing in normal driving
ACCEL_RATE_LIMIT = 4.0 * DT_CTRL  # m/s^2 per frame
# The planner keeps asking for the brakes under the driver's gas, up to -1.8 m/s^2 with a car close ahead. All of that landed within 0.4 s of the foot coming
# off, so for a while after it a request that isn't for firm braking comes in at this rate
BRAKE_ONSET_ACCEL_BP = [-2.6, -1.6]  # m/s^2, the request: the backstop, this
BRAKE_ONSET_RATE = 1.5  # m/s^3
BRAKE_ONSET_FRAMES = round(1.5 / DT_CTRL)
# The panda takes no throttle command under the pedal, so the request would start from zero as the foot comes off, and a car speeding up would sag and come
# back. It starts at the car's own acceleration instead, but never above the first request: asked for less, or to brake, it starts there at once
RELEASE_HOLD_FRAMES = round(0.1 / DT_CTRL)  # speed control comes back a few frames after the pedal
RELEASE_ACCEL_MAX = 2.0  # m/s^2

FULL_BRAKE_SPAN = 0.5  # m/s^2 above ACCEL_MIN where the brake starts to blend toward all there is

# drive_helpers.should_stop's thresholds: a stopping state above the speed is no standstill to hold, a request under the acceleration is none to move off
VEGO_STOPPING = 0.3  # m/s
ACCEL_GO = 0.1  # m/s^2
# Taking over this slowly, a car that has stood still since it last moved off may be rolling back. Wheel speed has no sign
VEGO_RESUME_HOLD = 2.0  # m/s
RESUME_HOLD_FRAMES = int(1.0 / DT_CTRL)
# Where gravity beats the converter's push, the throttle takes over under the hold as it lets go. Released first, the car would roll back
HILL_START_MARGIN = 0.15  # m/s^2 of slope beyond COAST at rest
# The car needs 0.9-1.2 s from a go until its wheels turn, and until VEGO_STOPPING a planner that wavers would hold it again half way. A go from a hold that
# lasts longer than LAUNCH_COMMIT_FRAMES keeps its last request in place of anything less, until the car moves or LAUNCH_TIMEOUT_FRAMES are over. A shorter one
# is chatter behind a creeping car. A real stop in that window comes at VEGO_STOPPING, 0.25-0.7 m later in simulation
LAUNCH_COMMIT_FRAMES = round(0.15 / DT_CTRL)
LAUNCH_TIMEOUT_FRAMES = round(2.0 / DT_CTRL)
LAUNCH_ACCEL_MAX = 0.5  # m/s^2

# openpilot's controller only integrates, so a lasting shortfall took seconds to close. The car answers a request about CORRECTION_DELAY after it is made, so
# its acceleration is compared with the request from then: its own lag is left alone, and only what is still missing after it is corrected
CORRECTION_GAIN = 0.4
CORRECTION_MAX = 0.3  # m/s^2
CORRECTION_DELAY = 0.45  # s
CORRECTION_MIN_SPEED = 3.0  # m/s. Slower, launch, creep and hold decide
CORRECTION_RC = 0.15  # s
# Throttle only: under braking it chased the bumps in the measured acceleration and came back as a slow wave in the brakes
CORRECTION_ACCEL_BP = [-0.3, 0.0]  # m/s^2, the request: none, all

# At a steady highway speed the slope and the correction took the ripples of the road into the throttle, one to two a second: a faint surging. So at speed they
# move on slowly, and at once only by what is more than a ripple
RIPPLE_RC = 1.5  # s
RIPPLE_SLOPE = 0.08  # m/s^2
RIPPLE_CORRECTION = 0.07  # m/s^2
RIPPLE_SPEED_BP = [12.0, 16.0]  # m/s: none of it, all


def at(v: float, bp: list, values: list) -> float:
  return float(np.interp(v, bp, values))


class RippleFilter:
  """x, less what stays within band of its slow average"""
  def __init__(self, band: float):
    self.band = band
    self.slow = FirstOrderFilter(0.0, RIPPLE_RC, DT_CTRL)

  def reset(self) -> None:
    self.slow.x = 0.0

  def update(self, x: float, v_ego: float) -> float:
    slow = self.slow.update(x)
    band = self.band * at(v_ego, RIPPLE_SPEED_BP, [0.0, 1.0])
    return x - min(max(x - slow, -band), band)


@dataclasses.dataclass
class Command:
  throttle: int = P.THROTTLE_INACTIVE
  rpm: int = P.RPM_MIN
  brake: int = P.BRAKE_MIN
  brake_active: bool = False  # as the camera reports it in ES_Distance
  brake_lamp: bool = False


class GasBrake:
  """update() at 100 Hz, also while the driver has the speed: the slope estimate is then ready when openpilot takes over"""
  def __init__(self):
    self.slope_filter = FirstOrderFilter(0.0, SLOPE_RC, DT_CTRL)
    self.slope_ripple = RippleFilter(RIPPLE_SLOPE)

    self.accel_last = 0.0
    self.active_frames = 0  # since speed control last took over
    self.gas_frames = 0  # left to go since the driver's gas
    self.rpm_last: float | None = None

    self.holding = False
    self.hold_brake = 0.0
    self.launch_frames = 0
    self.launch_accel = 0.0
    self.resume_frames = 0
    self.stood_still = False

    self.braking = False
    self.shut = False  # the throttle
    self.shut_share = 0.0  # of its engine braking that has arrived

    self.asked: deque = deque(maxlen=round(CORRECTION_DELAY / DT_CTRL) + 1)
    self.correction = 0.0
    self.correction_filter = FirstOrderFilter(0.0, CORRECTION_RC, DT_CTRL)
    self.correction_ripple = RippleFilter(RIPPLE_CORRECTION)

    self.brake_active = False
    self.brake_lamp = False
    self.lamp_frames = 0
    self.lamp_accel = FirstOrderFilter(0.0, 0.15, DT_CTRL)

  def update_slope(self, CC, CS) -> float:
    """m/s^2 gravity takes away. The car's accelerometer reads its acceleration plus gravity, so less the wheels' acceleration it is the slope, level within
    0.2 deg over a drive. The comma's own pitch carries a calibration residual of 1-2 deg, a climb that isn't there: only for a car whose sensor is silent."""
    self.slope_filter.update_alpha(SLOPE_RC_BRAKING if self.braking and CS.out.vEgo > SLOPE_RC_BRAKING_MIN_SPEED else SLOPE_RC)
    if CS.accel_long is not None:
      accel_long = CS.accel_long
      if accel_long != 0.0:
        accel_long += math.copysign(P.G_SENSOR_DEADBAND, accel_long)
      self.slope_filter.update(accel_long - CS.out.aEgo)
    elif len(CC.orientationNED) == 3:
      self.slope_filter.update(math.sin(CC.orientationNED[1]) * ACCELERATION_DUE_TO_GRAVITY)
    slope = self.slope_ripple.update(self.slope_filter.x, CS.out.vEgo)
    return float(np.clip(slope, -SLOPE_MAX, SLOPE_MAX))

  def update_launch(self, actuators, CS) -> tuple[float, bool, bool]:
    """(the request, whether the planner wants to stop, whether the car is committed to moving off)"""
    v_ego = CS.out.vEgo
    stop_request = actuators.longControlState == LongCtrlState.stopping
    if self.launch_frames > 0:
      self.launch_frames += 1
      if (stop_request and self.launch_frames <= LAUNCH_COMMIT_FRAMES) or v_ego >= VEGO_STOPPING or \
         self.launch_frames > LAUNCH_TIMEOUT_FRAMES or CS.out.brakePressed:
        self.launch_frames = 0
    launching = self.launch_frames > LAUNCH_COMMIT_FRAMES
    accel = actuators.accel
    if accel >= ACCEL_GO:
      self.launch_accel = min(accel, LAUNCH_ACCEL_MAX)
    elif launching:
      # any request under a go, not only in the stopping state: that state arrives a frame after the request it belongs to
      accel = self.launch_accel
    return accel, stop_request, launching

  def update_request(self, accel_req: float) -> float:
    """The request without steps"""
    self.active_frames += 1
    if self.active_frames == 1:
      self.accel_last = min(self.accel_last, max(accel_req, 0.0))
    down = ACCEL_RATE_LIMIT
    if self.accel_last <= 0.0 and self.active_frames <= BRAKE_ONSET_FRAMES:
      down = at(accel_req, BRAKE_ONSET_ACCEL_BP, [ACCEL_RATE_LIMIT, BRAKE_ONSET_RATE * DT_CTRL])
    self.accel_last = rate_limit(accel_req, self.accel_last, -down, ACCEL_RATE_LIMIT)
    return self.accel_last

  def update_correction(self, accel: float, stop_request: bool, CS) -> None:
    self.asked.append(accel)
    if len(self.asked) == self.asked.maxlen and CS.out.vEgo >= CORRECTION_MIN_SPEED and not stop_request:
      missing = float(np.clip(CORRECTION_GAIN * (self.asked[0] - CS.out.aEgo), -CORRECTION_MAX, CORRECTION_MAX))
      missing *= at(accel, CORRECTION_ACCEL_BP, [0.0, 1.0])
      self.correction = self.correction_ripple.update(float(self.correction_filter.update(missing)), CS.out.vEgo)
    else:
      self.reset_correction()

  def reset_correction(self) -> None:
    self.correction_filter.x = 0.0
    self.correction_ripple.reset()
    self.correction = 0.0

  def get_throttle(self, v_ego: float, accel_ff: float, open_floor: float) -> tuple[float, float]:
    """(throttle, CVT speed)"""
    hold = at(v_ego, P.THROTTLE_BP, P.THROTTLE_HOLD_V)
    rpm_coast = at(v_ego, P.RPM_COAST_BP, P.RPM_COAST_V)
    if self.shut:
      return float(P.THROTTLE_MIN), rpm_coast

    if accel_ff < open_floor:
      # EyeSight reaches most of this band with the throttle open and no brake, which this map can't: it brakes lightly here
      throttle = float(P.THROTTLE_INACTIVE)
    else:
      # a chord to the floor: the bottom few hundred counts are nearly flat, so a slope would miss both ends
      gain = at(v_ego, P.THROTTLE_BP, P.THROTTLE_GAIN_V)
      join = max(0.0, open_floor + P.THROTTLE_CHORD_MIN)
      throttle = hold + accel_ff * gain if accel_ff >= join else at(accel_ff, [open_floor, join], [P.THROTTLE_INACTIVE, hold + join * gain])
    # below about 2200 counts the camera holds the CVT speed near RPM_COAST instead of following the throttle
    rpm = at(v_ego, P.RPM_HOLD_BP, P.RPM_HOLD_V) + (throttle - hold) * at(v_ego, P.RPM_PER_THROTTLE_BP, P.RPM_PER_THROTTLE_V)
    return throttle, max(rpm, rpm_coast)

  def get_brake(self, v_ego: float, accel: float, accel_ff: float, brake_zero: float, offset: float) -> float:
    brake = max(0.0, (brake_zero - accel_ff) * P.BRAKE_GAIN)
    brake = max(0.0, brake - offset * at(brake, P.BRAKE_OFFSET_FADE_BP, [1.0, 0.0]))
    taper = at(v_ego, P.BRAKE_TAPER_BP, P.BRAKE_TAPER_V)
    brake *= taper + (1.0 - taper) * at(accel, [P.ACCEL_MIN + FULL_BRAKE_SPAN, P.ACCEL_MIN + 2 * FULL_BRAKE_SPAN], [1.0, 0.0])
    # the planner's floor asks for all the brake there is, which the law leaves up to 70 counts short of
    return max(brake, at(accel, [P.ACCEL_MIN, P.ACCEL_MIN + FULL_BRAKE_SPAN], [P.BRAKE_MAX_V[0], 0.0]))

  def update_hold(self, accel_req: float, stopping: bool, slope: float, CS) -> float:
    """The brake wanted for standing still, 0 for none"""
    if stopping and CS.out.standstill:
      self.holding = True
    elif accel_req >= ACCEL_GO:
      # once stopped, only a request to go ends it: a car rolling back reads as moving off, just when it needs holding
      if self.holding:
        self.launch_frames = 1
      self.holding = False
    # after the driver's pedal the planner starts over from the measured acceleration, which reads rolling back as speeding up
    if CS.out.vEgo >= VEGO_RESUME_HOLD:
      self.resume_frames = 0
    elif self.resume_frames > 0:
      self.resume_frames -= 1
      self.holding = self.holding or accel_req < 0.0
    hold = P.HOLD_BRAKE if stopping or self.holding else 0.0
    rate = at(slope, P.HOLD_BRAKE_RATE_BP, P.HOLD_BRAKE_RATE_V)
    if not CS.out.standstill and slope < P.HOLD_BRAKE_RATE_BP[0]:
      rate *= P.HOLD_BRAKE_ROLLING
    self.hold_brake = rate_limit(hold, self.hold_brake, -P.HOLD_BRAKE_RELEASE * DT_CTRL, rate * DT_CTRL)
    return hold

  def update_active(self, actuators, slope: float, CS) -> Command:
    v_ego = CS.out.vEgo
    accel_req, stop_request, launching = self.update_launch(actuators, CS)
    hill_start = self.hold_brake > 0.0 and not self.holding and accel_req >= 0.0 and slope > P.COAST_V[0] + HILL_START_MARGIN
    if hill_start:
      self.accel_last = accel_req
    accel = self.update_request(accel_req)
    self.update_correction(accel, stop_request, CS)
    accel_ff = accel + slope + self.correction

    # The brake starts at the open throttle's floor, and the throttle shuts only once the brake carries the difference
    coast = at(v_ego, P.COAST_BP, P.COAST_V)
    open_floor = coast + P.HANDOFF_BIAS * at(v_ego, P.HANDOFF_TAPER_BP, P.HANDOFF_TAPER_V)
    offset = at(v_ego, P.BRAKE_OFFSET_BP, P.BRAKE_OFFSET_V)
    if self.shut:
      self.shut = accel_ff < coast
    else:
      hyst = P.HANDOFF_HYST + offset / P.BRAKE_GAIN if open_floor > coast else P.CRAWL_HYST
      self.shut = accel_ff < coast - hyst
    throttle, rpm = self.get_throttle(v_ego, accel_ff, open_floor)

    # The brake's zero follows the throttle's deceleration as it arrives, not as it is commanded, so neither shutting nor opening steps the brake
    self.shut_share = rate_limit(float(self.shut), self.shut_share, -DT_CTRL / P.HANDOFF_OPEN_TIME, DT_CTRL / P.HANDOFF_SHUT_TIME)
    brake_zero = open_floor + (coast - open_floor) * self.shut_share
    brake_zero += at(v_ego, P.CREEP_BP, P.CREEP_V) * at(accel, [0.0, 0.2], [1.0, 0.0]) * self.shut_share
    brake = self.get_brake(v_ego, accel, accel_ff, brake_zero, offset)

    hold = self.update_hold(accel_req, stop_request and v_ego < VEGO_STOPPING and not launching, slope, CS)
    if hill_start and hold == 0.0:
      brake = max(brake, self.hold_brake)
    elif hold > 0.0 or self.hold_brake > 0.0:
      throttle, rpm = float(P.THROTTLE_MIN), float(P.RPM_STANDSTILL)
      brake = max(brake, self.hold_brake)
      self.shut = True
      # the request that gives the brake now on the car, so leaving the hold neither steps the throttle nor unwinds the ramp first
      self.accel_last = brake_zero - brake / P.BRAKE_GAIN - slope

    counts = int(round(brake))
    if counts < (P.BRAKE_DEADBAND_RELEASE if self.braking else P.BRAKE_DEADBAND):
      counts = 0
    self.braking = counts > 0

    rpm = rpm if self.rpm_last is None else rate_limit(rpm, self.rpm_last, -P.RPM_RATE_DOWN * DT_CTRL, P.RPM_RATE_UP * DT_CTRL)
    self.rpm_last = rpm

    # The panda drops a frame over its limits instead of trimming it, so they are kept here
    return Command(throttle=int(np.clip(round(throttle), P.THROTTLE_MIN, at(v_ego, P.THROTTLE_MAX_BP, P.THROTTLE_MAX_V))),
                   rpm=int(np.clip(round(rpm), P.RPM_MIN, P.RPM_MAX)),
                   brake=int(np.clip(counts, P.BRAKE_MIN, at(v_ego, P.BRAKE_MAX_BP, P.BRAKE_MAX_V))))

  def reset(self, CS) -> None:
    """While the driver has the speed"""
    self.holding = False
    self.launch_frames = 0
    self.resume_frames = RESUME_HOLD_FRAMES if self.stood_still else 0
    self.gas_frames = RELEASE_HOLD_FRAMES if CS.out.gasPressed else max(self.gas_frames - 1, 0)
    self.accel_last = float(np.clip(CS.out.aEgo, 0.0, RELEASE_ACCEL_MAX)) if self.gas_frames > 0 else 0.0
    self.active_frames = 0
    self.braking = False
    self.shut = False
    self.shut_share = 0.0
    self.hold_brake = 0.0
    self.asked.clear()
    self.reset_correction()
    self.rpm_last = None  # so its rate limit starts from the map

  def update_lamp(self, brake: int, CS) -> None:
    self.lamp_accel.update(CS.out.aEgo)
    self.lamp_frames = self.lamp_frames + 1 if brake >= P.LAMP_ON else 0
    crawl = CS.out.vEgo < P.LAMP_CRAWL[int(self.brake_lamp)]
    if self.brake_lamp:
      self.brake_lamp = brake > P.LAMP_OFF and (crawl or self.lamp_accel.x <= P.LAMP_DECEL_OFF)
    else:
      self.brake_lamp = self.lamp_frames >= round(P.LAMP_DELAY / DT_CTRL) and (crawl or self.lamp_accel.x <= P.LAMP_DECEL_ON)

  def update(self, CC, CS) -> Command:
    slope = self.update_slope(CC, CS)
    if CS.out.standstill:
      self.stood_still = True
    elif CS.out.vEgo >= VEGO_RESUME_HOLD or (CC.longActive and CC.actuators.accel >= ACCEL_GO):
      self.stood_still = False

    if CC.longActive:
      command = self.update_active(CC.actuators, slope, CS)
    else:
      self.reset(CS)
      command = Command()

    self.brake_active = command.brake > (P.BRAKE_ACTIVE_OFF if self.brake_active else P.BRAKE_ACTIVE_ON)
    self.update_lamp(command.brake, CS)
    command.brake_active, command.brake_lamp = self.brake_active, self.brake_lamp
    return command
