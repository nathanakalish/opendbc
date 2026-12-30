"""comma's Subaru state, and what else this car says"""
from opendbc.can import CANParser
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.subaru import carstate
from opendbc.car.subaru.impreza_2020.low_set_speed import LowSetSpeed
from opendbc.car.subaru.values import DBC, CanBus

ButtonEvent = structs.CarState.ButtonEvent
GearShifter = structs.CarState.GearShifter

FRESH = 100_000_000  # ns, five frames of a 50 Hz message. An older value is unknown, not what it was

# Once the camera has faulted under openpilot, or was handed the car while it was driving, the car may acknowledge every ES_Brake for the rest of that ignition
# and apply no pressure. Two signs of it, each reported as accFaulted ("Cruise Fault: Restart the Car") until carstate starts over, which a key cycle does:
# - the camera reports Cruise_Brake_Fault right at the start. It faults only after openpilot has driven in this ignition: none of 34 fresh starts had it
# - braking is asked for and none applied: BRAKE_CHECK_MIN or more for half a second while moving, without a pedal, and no pressure on either side. Five normal
#   drives never had 0.1 s of that; the one with the fault had 5.7 s
BRAKE_CHECK_MIN = 200  # counts, about 1.1 m/s^2
BRAKE_CHECK_SPEED = 3.0  # m/s
BRAKE_CHECK_FRAMES = round(0.5 / DT_CTRL)

# A foot resting on the pedal closes the stop lamp switch before the brake switch, which needs pressure. openpilot went on braking under one for 0.56 s, and
# the engine computer took it for a cruise fault: no cruise until the next ignition. The longest it has waited without one is 0.47 s. Held for a tenth, because
# the lamp switch once read closed for 40 ms as openpilot's own brake lamps lit
BRAKE_TOUCH_FRAMES = round(0.1 / DT_CTRL)

# The CVT's manual steps after a tap on a paddle: Transmission.Gear reads 137 in 1st and 8 more per step, 129 for a moment in between. They were never read in
# P, R or N in 65 drives. A step counts as D for the length of a tap, after which the car goes back by itself or the driver does. Held longer it isn't: the
# throttle, coasting and CVT tables were all measured in D
MANUAL_GEARS = frozenset({129, *range(137, 137 + 8 * 8, 8)})
MANUAL_GEAR_FRAMES = round(3.0 / DT_CTRL)


class SetSpeedButtons:
  """SET and RES, as they go down and come up"""
  TYPES = {"Set": ButtonEvent.Type.decelCruise, "Resume": ButtonEvent.Type.accelCruise}

  def __init__(self):
    self.down = dict.fromkeys(self.TYPES, False)

  def update(self, buttons) -> list[ButtonEvent]:
    before, self.down = self.down, {name: buttons[name] == 1 for name in self.TYPES}
    return [ButtonEvent(pressed=down, type=self.TYPES[name]) for name, down in self.down.items() if down != before[name]]


class DistanceButtons:
  """The two for the follow distance aren't on the bus. The camera answers them with a distance of its own, 1 to 4 in ES_DashStatus. It is 0 with the main
  switch off, and from the moment the camera has a fault, which it gets some time after openpilot has taken over the gas and brakes: then nobody hears of them.

  openpilot has fewer steps, and a press past 1 or 4 doesn't show. So arriving at either end counts twice: from there every openpilot step can be reached."""
  MORE, LESS = ButtonEvent.Type.gapAdjustCruise, ButtonEvent.Type.altButton2
  ENDS = (1, 4)

  def __init__(self):
    self.distance = 0

  def update(self, distance: int, camera_off: bool) -> list[ButtonEvent]:
    """Only as they go down: comma's one button, which goes round, acts as it comes up"""
    before, self.distance = self.distance, 0 if camera_off else distance
    if 0 in (before, self.distance) or before == self.distance:
      return []
    pressed = ButtonEvent(pressed=True, type=self.MORE if self.distance > before else self.LESS)
    return [pressed] * (2 if self.distance in self.ENDS else 1)


class LaneKeepButton:
  """The button isn't on the bus. The camera answers it by turning its own lane keeping on or off, which LKAS_Dash_State shows (0 = off). It also shows 0 while
  the camera has switched itself off, its view blocked or with a fault: that isn't a press, and neither is coming back from it."""
  SETTLED_FRAMES = round(1.0 / DT_CTRL)

  def __init__(self):
    self.on: bool | None = None
    self.settled_frames = 0  # since the camera last wasn't itself

  def update(self, dash_state: float, camera_off: bool, seen: bool) -> bool:
    """True in the frame the driver's press shows"""
    self.settled_frames = 0 if camera_off or not seen else self.settled_frames + 1
    if self.settled_frames < self.SETTLED_FRAMES:
      self.on = None
      return False
    on = dash_state != 0
    pressed = self.on is not None and on != self.on
    self.on = on
    return pressed


class CarState(carstate.CarState):
  def __init__(self, CP):
    super().__init__(CP)
    self.manual_gear_frames = 0
    self.lane_keep_button = LaneKeepButton()

    # with the gas and brakes openpilot's
    self.accel_long: float | None = None  # what the car's own accelerometer reads, None without a fresh one
    self.set_speed = 0.0  # in the cluster's unit
    self.mph = True  # is that
    self.set_speed_buttons = SetSpeedButtons()
    self.distance_buttons = DistanceButtons()
    self.low_set_speed = LowSetSpeed()
    self.es_brake_sent = 0  # by carcontroller.py, in the last frame
    self.brake_touch_frames = 0
    self.brake_switch_seen = False
    self.brake_check_frames = 0
    self.camera_faulted_at_start: bool | None = None
    self.brakes_unresponsive = False

  def update(self, can_parsers) -> structs.CarState:
    ret = super().update(can_parsers)
    cp, cp_cam = can_parsers[Bus.pt], can_parsers[Bus.cam]

    self.manual_gear_frames = self.manual_gear_frames + 1 if int(cp.vl["Transmission"]["Gear"]) in MANUAL_GEARS else 0
    if 0 < self.manual_gear_frames <= MANUAL_GEAR_FRAMES:
      ret.gearShifter = GearShifter.drive

    events: list[ButtonEvent] = []
    dash = cp_cam.vl["ES_DashStatus"]
    camera_off = bool(dash["Cruise_Soft_Disable"] or dash["Cruise_Fault"])
    if self.lane_keep_button.update(cp_cam.vl["ES_LKAS_State"]["LKAS_Dash_State"], camera_off,
                                    cp_cam.ts_nanos["ES_LKAS_State"]["LKAS_Dash_State"] > 0):
      events.append(ButtonEvent(pressed=True, type=ButtonEvent.Type.lkas))

    if self.CP.openpilotLongitudinalControl:
      events += self.set_speed_buttons.update(cp.vl["Cruise_Buttons"])
      events += self.distance_buttons.update(int(dash["Cruise_Distance"]), camera_off)
      self.update_long(ret, cp, cp_cam)
    ret.buttonEvents = events  # once: what is in the old list is gone with a new one
    return ret

  def update_long(self, ret, cp, cp_cam) -> None:
    now = cp.ts_nanos["Wheel_Speeds"]["FL"]
    self.accel_long = cp.vl["G_Sensor"]["Longitudinal"] if self.is_fresh(cp, "G_Sensor", "Longitudinal", now) else None

    ret.brakePressed = self.update_brake_touch(ret.brakePressed, cp.vl["BodyInfo"]["BRAKE"] == 1)
    # the camera's own cruise holding the car. It runs along blindly, and longcontrol would wait for it
    ret.cruiseState.standstill = False

    self.set_speed = cp_cam.vl["ES_DashStatus"]["Cruise_Set_Speed"]
    self.mph = cp.vl["Dashlights"]["UNITS"] == 1
    if self.mph:
      buttons = cp.vl["Cruise_Buttons"]
      self.set_speed = self.low_set_speed.update(ret.cruiseState.available, ret.cruiseState.enabled, buttons["Set"] == 1, buttons["Resume"] == 1,
                                                 int(self.set_speed), ret.vEgo, ret.gasPressed)
      ret.cruiseState.speed = self.set_speed * CV.MPH_TO_MS

    self.update_brake_check(ret, cp, cp_cam, now)
    if self.camera_faulted_at_start or self.brakes_unresponsive:
      ret.accFaulted = True

  @staticmethod
  def is_fresh(cp, message: str, signal: str, now: int) -> bool:
    seen = cp.ts_nanos[message][signal]
    return seen > 0 and now - seen < FRESH

  def update_brake_touch(self, switch: bool, foot: bool) -> bool:
    """A foot on the pedal while openpilot brakes counts as the brake, until the foot is off or the switch has closed"""
    self.brake_switch_seen = foot and (self.brake_switch_seen or switch)
    touching = foot and not self.brake_switch_seen and (self.brake_touch_frames > 0 or self.es_brake_sent > 0)
    self.brake_touch_frames = self.brake_touch_frames + 1 if touching else 0
    return switch or self.brake_touch_frames > BRAKE_TOUCH_FRAMES

  def update_brake_check(self, ret, cp, cp_cam, now: int) -> None:
    if self.camera_faulted_at_start is None and cp_cam.ts_nanos["ES_Brake"]["Cruise_Brake_Fault"] > 0 and now > 0:
      self.camera_faulted_at_start = bool(cp_cam.vl["ES_Brake"]["Cruise_Brake_Fault"])

    pressure = cp.vl["Brake_Pressure_L_R"]
    none = self.is_fresh(cp, "Brake_Pressure_L_R", "Brake_1", now) and pressure["Brake_1"] + pressure["Brake_2"] == 0
    asked = self.es_brake_sent >= BRAKE_CHECK_MIN and ret.vEgo > BRAKE_CHECK_SPEED and not ret.brakePressed and not ret.gasPressed
    self.brake_check_frames = self.brake_check_frames + 1 if asked and none else 0
    if self.brake_check_frames >= BRAKE_CHECK_FRAMES:
      self.brakes_unresponsive = True

  @staticmethod
  def get_can_parsers(CP):
    parsers = carstate.CarState.get_can_parsers(CP)
    if CP.openpilotLongitudinalControl:
      # nan: they may be missing without the car's messages counting as invalid
      extra = [("G_Sensor", float("nan")), ("Brake_Pressure_L_R", float("nan")), ("Cruise_Buttons", float("nan"))]
      parsers[Bus.pt] = CANParser(DBC[CP.carFingerprint][Bus.pt], extra, CanBus.main)
    return parsers
