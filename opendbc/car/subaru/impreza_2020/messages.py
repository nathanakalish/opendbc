"""The frames EyeSight would send, with what openpilot has to say in them. Each starts from the camera's own latest one."""
from opendbc.car import structs
from opendbc.car.subaru.impreza_2020.gas_brake import Command
from opendbc.car.subaru.impreza_2020.tuning import GasBrake
from opendbc.car.subaru.values import CanBus

VisualAlert = structs.CarControl.HUDControl.VisualAlert

# LKAS_Alert: sounds and pictures on the cluster
FCW, LANE_RIGHT, LANE_LEFT = 2, 11, 12
CRUISE_OFF_BEEP, CRUISE_OFF_CHIME = 24, 26
LKAS_SOUNDS = (27, 30)  # lane keep off, "keep hands on wheel off"
# LKAS_Alert_Msg
HANDS_ON_WHEEL, HANDS_ON_WHEEL_OFF = 1, 7
# Cruise_State_Msg: the camera's own cruise is off, can't be set, isn't ready
CRUISE_MESSAGES = (1, 4, 5, 6, 7, 8, 11)


def start(msg: dict, frame: int) -> dict:
  return {**msg, "COUNTER": frame % 0x10}


def create_es_lkas_state(packer, frame, msg, CC, cruise_on: bool, camera_off_beep: bool):
  """The lane lines and the steering lamp, for a car whose gas and brakes openpilot has"""
  values, hud = start(msg, frame), CC.hudControl

  # what the camera says about its own lane keeping, which openpilot has replaced
  if values["LKAS_Alert_Msg"] == HANDS_ON_WHEEL:
    values["LKAS_Alert_Msg"] = 0
  if values["LKAS_Alert"] in LKAS_SOUNDS or (values["LKAS_Alert"] == 28 and values["LKAS_Alert_Msg"] == HANDS_ON_WHEEL_OFF):
    values["LKAS_Alert"] = 0
  # and about its own cruise, which runs along blindly while openpilot drives: it times out a standstill openpilot holds, or faults. Once openpilot is off
  # these are true
  if CC.enabled and values["LKAS_Alert"] in (CRUISE_OFF_BEEP, CRUISE_OFF_CHIME):
    values["LKAS_Alert"] = 0
  if camera_off_beep and values["LKAS_Alert"] == CRUISE_OFF_BEEP:
    values["LKAS_Alert"] = 0
  if values["LKAS_Alert_Msg"] == HANDS_ON_WHEEL_OFF:
    values["LKAS_Alert_Msg"] = 0

  if hud.visualAlert == VisualAlert.steerRequired:
    values["LKAS_Alert_Msg"] = HANDS_ON_WHEEL
  if hud.visualAlert == VisualAlert.ldw and values["LKAS_Alert"] == 0:  # the camera's own may be more important
    if hud.leftLaneDepart:
      values["LKAS_Alert"] = LANE_LEFT
    elif hud.rightLaneDepart:
      values["LKAS_Alert"] = LANE_RIGHT
  if hud.visualAlert == VisualAlert.fcw:  # on the cluster, because ES_Infotainment only reaches the head unit
    values["LKAS_Alert"] = FCW

  if CC.enabled or CC.latActive:
    values["LKAS_ACTIVE"] = 1
    # without these the cluster draws no line at all
    values["LKAS_Left_Line_Enable"] = 1
    values["LKAS_Right_Line_Enable"] = 1
  # The lamp: 2 = green while it steers, 1 = white while cruise could be set, 0 = dark. The lines: 2 = green, 1 = white, 0 = gray
  values["LKAS_Dash_State"] = 2 if CC.latActive else 1 if cruise_on else 0
  color = 2 if CC.latActive else 1 if CC.enabled else 0
  values["LKAS_Left_Line_Visible"] = color if hud.leftLaneVisible else 0
  values["LKAS_Right_Line_Visible"] = color if hud.rightLaneVisible else 0
  return packer.make_can_msg("ES_LKAS_State", CanBus.main, values)


def create_es_dashstatus(packer, frame, msg, CC, cruise_on: bool, set_speed: float, lead_visible: bool, brake_lights: bool, standstill: bool):
  values = start(msg, frame)
  values["Cruise_Set_Speed"] = set_speed
  values["Car_Follow"] = int(lead_visible)
  values["PCB_Off"] = 1  # the car's automatic emergency braking is off while openpilot has the brakes, and the cluster says so
  values["LDW_Off"] = 0
  values["Cruise_Fault"] = 0
  # The camera says Cruise_On with the car's cruise off when it has switched itself off (its view is blocked) or has a fault. openpilot does without its cruise,
  # so the cluster goes by the car's own main switch
  values["Cruise_On"] = int(cruise_on)
  if not cruise_on:
    values["Display_Own_Car"] = 1
  if CC.enabled and values["Cruise_State_Msg"] in CRUISE_MESSAGES:
    values["Cruise_State_Msg"] = 0

  values["Cruise_State"] = int(CC.longActive and standstill)  # HOLD
  # green while openpilot has the gas and brakes, white while the main switch is on and it hasn't, also under the driver's gas
  values["Cruise_Activated_Dash"] = int(CC.longActive)
  values["Cruise_Disengaged_Dash"] = int(cruise_on and not CC.longActive)
  values["Cruise_Distance"] = CC.hudControl.leadDistanceBars
  values["Brake_Lights"] = int(values["Brake_Lights"] or brake_lights)  # on the picture of the car
  # both stay on once they come: after 5 s the crossed out EyeSight mark replaces the lead car and the distance bars
  values["Cruise_Soft_Disable"] = 0
  values["Cruise_Status_Msg"] = 0

  if values["LKAS_State_Msg"] in (2, 3):  # the camera's lane keeping is off, keep your hands on the wheel
    values["LKAS_State_Msg"] = 0
  return packer.make_can_msg("ES_DashStatus", CanBus.main, values)


def create_es_brake(packer, frame, msg, active: bool, command: Command):
  values = start(msg, frame)
  values["AEB_Status"] = 0  # this is the only ES_Brake the brakes see: the camera's status next to openpilot's pressure would be a frame EyeSight never makes
  values["Cruise_Brake_Fault"] = 0
  values["Cruise_Activated"] = active
  values["Brake_Pressure"] = command.brake
  values["Cruise_Brake_Active"] = command.brake > 0
  values["Cruise_Brake_Lights"] = command.brake_lamp
  return packer.make_can_msg("ES_Brake", CanBus.main, values)


def create_es_status(packer, frame, msg, active: bool, command: Command):
  values = start(msg, frame)
  values["Cruise_RPM"] = command.rpm
  values["Cruise_Fault"] = 0
  values["Cruise_Activated"] = active
  values["Brake_Lights"] = command.brake > 0
  return packer.make_can_msg("ES_Status", CanBus.main, values)


def create_es_distance(packer, frame, msg, cancel: bool, command: Command):
  values = start(msg, frame)
  values["Cruise_Throttle"] = command.throttle
  values["Cruise_Soft_Disable"] = 0
  values["Cruise_Fault"] = 0
  values["Cruise_Brake_Active"] = command.brake_active
  if cancel:
    values["Cruise_Cancel"] = 1
    values["Cruise_Throttle"] = GasBrake.THROTTLE_INACTIVE
  return packer.make_can_msg("ES_Distance", CanBus.main, values)
