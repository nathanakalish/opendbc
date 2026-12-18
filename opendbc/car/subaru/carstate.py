import copy
from opendbc.can import CANDefine, CANParser
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarStateBase
from opendbc.car.subaru.values import DBC, CanBus, SubaruFlags
from opendbc.car import CanSignalRateCalculator

from opendbc.sunnypilot.car.subaru.mads import MadsCarState
from opendbc.sunnypilot.car.subaru.stop_and_go import SnGCarState

G_SENSOR_TIMEOUT = 100_000_000  # ns, five of its 50 Hz frames

# Drive 10c (12-18): Force Offroad at 67 mph handed the car to the stock camera, which had faulted under openpilot
# long, and openpilot came back up 5 minutes later still at speed. For the rest of that ignition cycle the car
# acknowledged every ES_Brake (Brake_Status.ES_Brake) and applied no pressure. Two latches, both reported as
# accFaulted ("Cruise Fault: Restart the Car") until carstate restarts, which a key cycle does:
# - At startup the camera already reports Cruise_Brake_Fault. It faults only after openpilot has driven this
#   ignition cycle: 10c and 10d (both started with no key cycle), none of 34 fresh starts. Speed is not the test:
#   a cold boot while rolling (000000f0, 4.5 m/s, camera healthy) is safe.
# - Braking asked for and none applied: ES_Brake at or above BRAKE_CHECK_MIN for 0.5 s while moving with
#   no pedal, and the car's brake pressure (Brake_Pressure_L_R) reads 0 on both sides. Normal drives (102, 105, 106,
#   107, 10b) never had 0.1 s of that at 150 counts; 10c had 5.7 s runs at 200.
BRAKE_CHECK_MIN = 200  # counts, about 1.1 m/s^2 at BRAKE_GAIN
BRAKE_CHECK_V = 3.0  # m/s
BRAKE_CHECK_FRAMES = round(0.5 / DT_CTRL)


class CarState(CarStateBase, MadsCarState, SnGCarState):
  def __init__(self, CP, CP_SP):
    CarStateBase.__init__(self, CP, CP_SP)
    MadsCarState.__init__(self, CP, CP_SP)
    SnGCarState.__init__(self, CP, CP_SP)
    can_define = CANDefine(DBC[CP.carFingerprint][Bus.pt])
    self.shifter_values = can_define.dv["Transmission"]["Gear"]

    self.angle_rate_calulator = CanSignalRateCalculator(50)
    self.accel_long = None

    # ES_Brake pressure the controller sent last frame (carcontroller.py), for the brake check
    self.es_brake_sent = 0
    self.brake_check_frames = 0
    self.camera_faulted_at_start: bool | None = None
    self.brakes_unresponsive = False

  def update(self, can_parsers) -> tuple[structs.CarState, structs.CarStateSP]:
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]
    cp_alt = can_parsers[Bus.alt]
    ret = structs.CarState()
    ret_sp = structs.CarStateSP()

    throttle_msg = cp.vl["Throttle"] if not (self.CP.flags & SubaruFlags.HYBRID) else cp_alt.vl["Throttle_Hybrid"]
    ret.gasPressed = throttle_msg["Throttle_Pedal"] > 1e-5
    if self.CP.flags & SubaruFlags.PREGLOBAL:
      ret.brakePressed = cp.vl["Brake_Pedal"]["Brake_Pedal"] > 0
    else:
      cp_brakes = cp_alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else cp
      ret.brakePressed = cp_brakes.vl["Brake_Status"]["Brake"] == 1

    cp_es_distance = cp_alt if self.CP.flags & (SubaruFlags.GLOBAL_GEN2 | SubaruFlags.HYBRID) else cp_cam
    if not (self.CP.flags & SubaruFlags.HYBRID):
      eyesight_fault = bool(cp_es_distance.vl["ES_Distance"]["Cruise_Fault"])

      # if openpilot is controlling long, an eyesight fault is a non-critical fault. otherwise it's an ACC fault
      if self.CP.openpilotLongitudinalControl:
        ret.carFaultedNonCritical = eyesight_fault
      else:
        ret.accFaulted = eyesight_fault

    cp_wheels = cp_alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else cp
    self.parse_wheel_speeds(ret,
      cp_wheels.vl["Wheel_Speeds"]["FL"],
      cp_wheels.vl["Wheel_Speeds"]["FR"],
      cp_wheels.vl["Wheel_Speeds"]["RL"],
      cp_wheels.vl["Wheel_Speeds"]["RR"],
    )
    ret.standstill = ret.vEgoRaw == 0

    # The car's own accelerometer, for the grade feedforward. Optional, so a car without it falls back to
    # the pose: stale by more than a few of its frames, it reads as absent.
    if self.CP.openpilotLongitudinalControl:
      seen = cp.ts_nanos["G_Sensor"]["Longitudinal"]
      fresh = seen > 0 and cp_wheels.ts_nanos["Wheel_Speeds"]["FL"] - seen < G_SENSOR_TIMEOUT
      self.accel_long = cp.vl["G_Sensor"]["Longitudinal"] if fresh else None

    # continuous blinker signals for assisted lane change
    ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_lamp(50, cp.vl["Dashlights"]["LEFT_BLINKER"],
                                                                      cp.vl["Dashlights"]["RIGHT_BLINKER"])

    if self.CP.flags & SubaruFlags.HAS_BSM:
      ret.leftBlindspot = (cp.vl["BSD_RCTA"]["L_ADJACENT"] == 1) or (cp.vl["BSD_RCTA"]["L_APPROACHING"] == 1)
      ret.rightBlindspot = (cp.vl["BSD_RCTA"]["R_ADJACENT"] == 1) or (cp.vl["BSD_RCTA"]["R_APPROACHING"] == 1)

    cp_transmission = cp_alt if self.CP.flags & SubaruFlags.HYBRID else cp
    can_gear = int(cp_transmission.vl["Transmission"]["Gear"])
    ret.gearShifter = self.parse_gear_shifter(self.shifter_values.get(can_gear, None))

    if not (self.CP.flags & SubaruFlags.LKAS_ANGLE):
      ret.steeringAngleDeg = cp.vl["Steering_Torque"]["Steering_Angle"]
      steering_updated = len(cp.vl_all["Steering_Torque"]["Steering_Angle"]) > 0
    else:
      # Steering_Torque->Steering_Angle exists on SUBARU_FORESTER_2022, SUBARU_OUTBACK_2023, SUBARU_ASCENT_2023 where
      # it is identical to Steering_2's signal. However, it is always zero on newer LKAS_ANGLE cars
      # such as 2024+ Crosstrek, 2023+ Ascent, etc. Use a universal signal for LKAS_ANGLE cars.
      ret.steeringAngleDeg = cp.vl["Steering_2"]["Steering_Angle"]
      steering_updated = len(cp.vl_all["Steering_2"]["Steering_Angle"]) > 0

    if not (self.CP.flags & SubaruFlags.PREGLOBAL):
      # ideally we get this from the car, but unclear if it exists. diagnostic software doesn't even have it
      ret.steeringRateDeg = self.angle_rate_calulator.update(ret.steeringAngleDeg, steering_updated)

    ret.steeringTorque = cp.vl["Steering_Torque"]["Steer_Torque_Sensor"]
    ret.steeringTorqueEps = cp.vl["Steering_Torque"]["Steer_Torque_Output"]

    steer_threshold = 75 if self.CP.flags & SubaruFlags.PREGLOBAL else 80
    ret.steeringPressed = abs(ret.steeringTorque) > steer_threshold

    cp_cruise = cp_alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else cp
    cp_es_brake = cp_alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else cp_cam

    if self.CP.flags & (SubaruFlags.HYBRID | SubaruFlags.LKAS_ANGLE):
      # ES_DashStatus->Cruise_Activated_Dash is likely intended for the dash display only, as it falls
      # during user gas override and at standstill. ES_Status is missing on hybrid, so we use ES_Brake instead

      # TODO: ES_Brake->Cruise_Activated has been seen staying high when Crosstrek 2025 angle LKAS user pressed
      #  brake while engaged at a stop. ES_Status and ES_DashStatus->Signal7 correctly fell, but is either missing or
      #  always zero on hybrids. Probably need to split angle & hybrid. 0x27 and 0x225 on hybrids may work for them.
      ret.cruiseState.enabled = cp_es_brake.vl["ES_Brake"]['Cruise_Activated'] != 0
      ret.cruiseState.available = cp_cam.vl["ES_DashStatus"]['Cruise_On'] != 0
    else:
      ret.cruiseState.enabled = cp_cruise.vl["CruiseControl"]["Cruise_Activated"] != 0
      ret.cruiseState.available = cp_cruise.vl["CruiseControl"]["Cruise_On"] != 0
    ret.cruiseState.speed = cp_cam.vl["ES_DashStatus"]["Cruise_Set_Speed"] * CV.KPH_TO_MS

    if (self.CP.flags & SubaruFlags.PREGLOBAL and cp.vl["Dash_State2"]["UNITS"] == 1) or \
       (not (self.CP.flags & SubaruFlags.PREGLOBAL) and cp.vl["Dashlights"]["UNITS"] == 1):
      ret.cruiseState.speed *= CV.MPH_TO_KPH

    ret.seatbeltUnlatched = cp.vl["Dashlights"]["SEATBELT_FL"] == 1
    ret.doorOpen = any([cp.vl["BodyInfo"]["DOOR_OPEN_RR"],
                        cp.vl["BodyInfo"]["DOOR_OPEN_RL"],
                        cp.vl["BodyInfo"]["DOOR_OPEN_FR"],
                        cp.vl["BodyInfo"]["DOOR_OPEN_FL"]])
    ret.steerFaultPermanent = cp.vl["Steering_Torque"]["Steer_Error_1"] == 1

    if self.CP.flags & SubaruFlags.PREGLOBAL:
      self.cruise_button = cp_cam.vl["ES_Distance"]["Cruise_Button"]
      self.ready = not cp_cam.vl["ES_DashStatus"]["Not_Ready_Startup"]
    else:
      ret.steerFaultTemporary = cp.vl["Steering_Torque"]["Steer_Warning"] == 1
      ret.cruiseState.nonAdaptive = cp_cam.vl["ES_DashStatus"]["Conventional_Cruise"] == 1
      # Cruise_State is a bitfield (bit0 HOLD, bit1 READY, bit3 OFF), so == 3 was testing
      # READY+HOLD and missing bare HOLD. It reports stock ACC holding itself, which never
      # happens while openpilot drives, and longcontrol's starting_condition blocks on it.
      ret.cruiseState.standstill = not self.CP.openpilotLongitudinalControl and \
                                   cp_cam.vl["ES_DashStatus"]["Cruise_State"] == 3
      ret.stockFcw = (cp_cam.vl["ES_LKAS_State"]["LKAS_Alert"] == 1) or \
                     (cp_cam.vl["ES_LKAS_State"]["LKAS_Alert"] == 2)

      self.es_lkas_state_msg = copy.copy(cp_cam.vl["ES_LKAS_State"])
      self.es_brake_msg = copy.copy(cp_es_brake.vl["ES_Brake"])

      # TODO: Hybrid cars don't have ES_Distance, need a replacement
      if not (self.CP.flags & SubaruFlags.HYBRID):
        # 8 is known AEB, there are a few other values related to AEB we ignore
        ret.stockAeb = (cp_es_distance.vl["ES_Brake"]["AEB_Status"] == 8) and \
                       (cp_es_distance.vl["ES_Brake"]["Brake_Pressure"] != 0)

        self.es_status_msg = copy.copy(cp_es_brake.vl["ES_Status"])
        self.cruise_control_msg = copy.copy(cp_cruise.vl["CruiseControl"])

    if not (self.CP.flags & SubaruFlags.HYBRID):
      self.es_distance_msg = copy.copy(cp_es_distance.vl["ES_Distance"])

    self.es_dashstatus_msg = copy.copy(cp_cam.vl["ES_DashStatus"])
    if self.CP.flags & SubaruFlags.SEND_INFOTAINMENT:
      self.es_infotainment_msg = copy.copy(cp_cam.vl["ES_Infotainment"])

    if self.CP.openpilotLongitudinalControl:
      self.update_brake_guard(ret, cp, cp_cam, cp_wheels)

    MadsCarState.update_mads(self, ret, can_parsers)
    SnGCarState.update_sng(self, ret, can_parsers)

    return ret, ret_sp

  def update_brake_guard(self, ret, cp, cp_cam, cp_wheels) -> None:
    if self.camera_faulted_at_start is None and cp_cam.ts_nanos["ES_Brake"]["Cruise_Brake_Fault"] > 0 and \
       cp_wheels.ts_nanos["Wheel_Speeds"]["FL"] > 0:
      self.camera_faulted_at_start = bool(cp_cam.vl["ES_Brake"]["Cruise_Brake_Fault"])

    # A pressure older than a few of its frames is unknown, not zero
    pressure = cp.vl["Brake_Pressure_L_R"]["Brake_1"] + cp.vl["Brake_Pressure_L_R"]["Brake_2"]
    seen = cp.ts_nanos["Brake_Pressure_L_R"]["Brake_1"]
    fresh = seen > 0 and cp_wheels.ts_nanos["Wheel_Speeds"]["FL"] - seen < G_SENSOR_TIMEOUT
    if self.es_brake_sent >= BRAKE_CHECK_MIN and ret.vEgo > BRAKE_CHECK_V and not ret.brakePressed and \
       not ret.gasPressed and fresh and pressure == 0:
      self.brake_check_frames += 1
    else:
      self.brake_check_frames = 0
    if self.brake_check_frames >= BRAKE_CHECK_FRAMES:
      self.brakes_unresponsive = True

    if self.camera_faulted_at_start or self.brakes_unresponsive:
      ret.accFaulted = True

  @staticmethod
  def get_can_parsers(CP, CP_SP):
    # Optional (NaN): read only by openpilot long, and never allowed to fail CAN validity
    pt_messages = [("G_Sensor", float('nan')), ("Brake_Pressure_L_R", float('nan'))] \
                  if CP.openpilotLongitudinalControl else []
    return {
      Bus.pt: CANParser(DBC[CP.carFingerprint][Bus.pt], pt_messages, CanBus.main),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus.camera),
      Bus.alt: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CanBus.alt)
    }
