"""comma's Subaru controller with this car's steering guard and, with the gas and brakes openpilot's, gas_brake.py"""
from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.lateral import apply_driver_steer_torque_limits, common_fault_avoidance
from opendbc.car.subaru import subarucan
from opendbc.car.subaru.carcontroller import MAX_STEER_RATE, MAX_STEER_RATE_FRAMES
from opendbc.car.subaru.impreza_2020 import messages
from opendbc.car.subaru.impreza_2020.gas_brake import GasBrake
from opendbc.car.subaru.impreza_2020.steer_guard import SteerGuard
from opendbc.car.subaru.values import DBC, CanBus, CarControllerParams, SubaruFlags

LEAD_HOLD_FRAMES = int(1.0 / DT_CTRL)  # the model drops a distant lead for a few tenths of a second at a time, which would flicker its picture on the cluster
# The camera beeps 0.3-0.4 s after it switches itself off and after it comes back. The message that goes with it isn't shown, so the beep is left out too
CAMERA_OFF_BEEP_FRAMES = int(1.0 / DT_CTRL)
NO_SET_SPEED = 60.0  # m/s. openpilot has a number far over any set speed for none


def get_dash_set_speed(CC, CS) -> float:
  """The number openpilot drives by, which may be another one than the car's. In the cluster's unit"""
  if 0.0 < CC.hudControl.setSpeed < NO_SET_SPEED:
    return round(CC.hudControl.setSpeed * (CV.MS_TO_MPH if CS.mph else CV.MS_TO_KPH))
  return CS.set_speed


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.p = CarControllerParams(CP)
    self.packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])

    self.apply_torque_last = 0
    self.steer_rate_counter = 0
    self.steer_guard = SteerGuard(self.p.STEER_MAX)

    self.gas_brake = GasBrake() if CP.openpilotLongitudinalControl else None
    self.lead_hold = 0
    self.camera_off = 0
    self.camera_off_frame = -CAMERA_OFF_BEEP_FRAMES  # when the camera last switched itself off or came back

  def update_steering(self, CC, CS):
    self.steer_guard.update(CS.out.steeringAngleDeg)
    torque = self.steer_guard.limit_torque(int(round(CC.actuators.torque * self.p.STEER_MAX)))
    torque = apply_driver_steer_torque_limits(torque, self.apply_torque_last, CS.out.steeringTorque, self.p)
    request = CC.latActive and not self.steer_guard.past_limit
    if not request:
      torque = 0

    self.steer_rate_counter, request = common_fault_avoidance(abs(CS.out.steeringRateDeg) > MAX_STEER_RATE, request, self.steer_rate_counter,
                                                              MAX_STEER_RATE_FRAMES)
    request = self.steer_guard.update_request(request)
    if not request:
      self.steer_rate_counter = 0
    self.apply_torque_last = torque
    return subarucan.create_steering_control(self.packer, torque, request)

  def update_long(self, CC, CS) -> list:
    """The gas, the brakes and the cluster, with openpilot in EyeSight's place"""
    assert self.gas_brake is not None
    can_sends = []
    command = self.gas_brake.update(CC, CS)
    CS.es_brake_sent = command.brake  # it checks that the car answers

    self.lead_hold = LEAD_HOLD_FRAMES if CC.hudControl.leadVisible else max(self.lead_hold - 1, 0)
    if self.frame % 10 == 0:
      camera_off = CS.es_dashstatus_msg["Cruise_Soft_Disable"]
      if camera_off != self.camera_off:
        self.camera_off, self.camera_off_frame = camera_off, self.frame
      cruise_on = CS.out.cruiseState.available
      can_sends.append(messages.create_es_dashstatus(self.packer, self.frame // 10, CS.es_dashstatus_msg, CC, cruise_on, get_dash_set_speed(CC, CS),
                                                     self.lead_hold > 0, command.brake_lamp or CS.out.brakePressed, CS.out.standstill))
      can_sends.append(messages.create_es_lkas_state(self.packer, self.frame // 10, CS.es_lkas_state_msg, CC, cruise_on,
                                                     self.frame - self.camera_off_frame < CAMERA_OFF_BEEP_FRAMES))
    if self.frame % 5 == 0:
      can_sends.append(messages.create_es_status(self.packer, self.frame // 5, CS.es_status_msg, CC.longActive, command))
      can_sends.append(messages.create_es_brake(self.packer, self.frame // 5, CS.es_brake_msg, CC.longActive, command))
      can_sends.append(messages.create_es_distance(self.packer, self.frame // 5, self.update_set_speed(CC, CS), CC.cruiseControl.cancel, command))
    return can_sends

  def update_set_speed(self, CC, CS) -> dict:
    """The camera's message, with the car's set speed where openpilot needs it"""
    msg, out = CS.es_distance_msg, CS.out
    asked, stop = bool(msg["Cruise_Set"] or msg["Cruise_Resume"]), bool(msg["Cruise_Cancel"] or out.brakePressed or CC.cruiseControl.cancel)
    wanted = CS.wanted_set_speed if CS.mph else 0
    return {**msg, **CS.cruise_taps.update(wanted, CS.engine_set_speed, out.cruiseState.enabled, not out.standstill, asked, stop)}

  def update_stock_long(self, CC, CS) -> list:
    """The way to cancel EyeSight's cruise, and the cluster as comma has it, but for its steering lamp: cruise can be on without the steering here"""
    can_sends, hud = [], CC.hudControl
    if self.frame % 10 == 0:
      can_sends.append(subarucan.create_es_dashstatus(self.packer, self.frame // 10, CS.es_dashstatus_msg, CC.enabled, False, CC.longActive, hud.leadVisible))
      can_sends.append(subarucan.create_es_lkas_state(self.packer, self.frame // 10, CS.es_lkas_state_msg, CC.latActive, hud.visualAlert,
                                                      hud.leftLaneVisible, hud.rightLaneVisible, hud.leftLaneDepart, hud.rightLaneDepart))
    if CC.cruiseControl.cancel:
      can_sends.append(subarucan.create_es_distance(self.packer, CS.es_distance_msg["COUNTER"] + 1, CS.es_distance_msg, CanBus.main, True))
    return can_sends

  def update(self, CC, CS, now_nanos):
    can_sends = []
    if self.frame % self.p.STEER_STEP == 0:
      can_sends.append(self.update_steering(CC, CS))
    can_sends += self.update_long(CC, CS) if self.CP.openpilotLongitudinalControl else self.update_stock_long(CC, CS)
    if self.CP.flags & SubaruFlags.SEND_INFOTAINMENT and self.frame % 10 == 0:
      can_sends.append(subarucan.create_es_infotainment(self.packer, self.frame // 10, CS.es_infotainment_msg, CC.hudControl.visualAlert))

    new_actuators = CC.actuators.as_builder()
    new_actuators.torque = self.apply_torque_last / self.p.STEER_MAX
    new_actuators.torqueOutputCan = self.apply_torque_last
    self.frame += 1
    return new_actuators, can_sends
