#!/usr/bin/env python3
import enum
import unittest
import numpy as np

from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.lateral import get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.subaru.carcontroller import get_safety_CP
from opendbc.car.subaru.values import CarControllerParams, SubaruSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.car.vehicle_model import VehicleModel
import opendbc.safety.tests.common as common
from functools import partial


class SubaruMsg(enum.IntEnum):
  Brake_Status      = 0x13c
  CruiseControl     = 0x240
  Throttle          = 0x40
  Steering_Torque   = 0x119
  Wheel_Speeds      = 0x13a
  ES_LKAS           = 0x122
  ES_LKAS_ANGLE     = 0x124
  ES_Brake          = 0x220
  ES_Distance       = 0x221
  ES_Status         = 0x222
  ES_DashStatus     = 0x321
  ES_LKAS_State     = 0x322
  ES_Infotainment   = 0x323
  Dashlights        = 0x390


SUBARU_MAIN_BUS = 0
SUBARU_ALT_BUS  = 1
SUBARU_CAM_BUS  = 2


def lkas_tx_msgs(alt_bus):
  return [[SubaruMsg.ES_LKAS,           SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Distance,       alt_bus],
          [SubaruMsg.ES_DashStatus,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_LKAS_State,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Infotainment,   SUBARU_MAIN_BUS]]


def fwd_blacklisted_addr():
  return {SUBARU_CAM_BUS: [SubaruMsg.ES_LKAS, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State, SubaruMsg.ES_Infotainment]}


class TestSubaruSafetyBase(common.CarSafetyTest):
  DBC = "subaru_global_2017_generated"
  SAFETY_MODEL = CarParams.SafetyModel.subaru

  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State,
                                               SubaruMsg.ES_Infotainment)}
  FWD_BLACKLISTED_ADDRS = fwd_blacklisted_addr()

  MAX_RT_DELTA = 940

  DRIVER_TORQUE_ALLOWANCE = 60
  DRIVER_TORQUE_FACTOR = 50

  ALT_MAIN_BUS = SUBARU_MAIN_BUS

  INACTIVE_GAS = 1818

  def _torque_driver_msg(self, torque):
    values = {"Steer_Torque_Sensor": torque}
    return self.packer.make_can_msg_safety("Steering_Torque", 0, values)

  def _speed_msg(self, speed):
    values = {s: speed * 3.6 for s in ["FR", "FL", "RR", "RL"]}
    return self.packer.make_can_msg_safety("Wheel_Speeds", self.ALT_MAIN_BUS, values)

  def _user_brake_msg(self, brake):
    values = {"Brake": brake}
    return self.packer.make_can_msg_safety("Brake_Status", self.ALT_MAIN_BUS, values)

  def _user_gas_msg(self, gas):
    values = {"Throttle_Pedal": gas}
    return self.packer.make_can_msg_safety("Throttle", 0, values)

  def _pcm_status_msg(self, enable):
    values = {"Cruise_Activated": enable}
    return self.packer.make_can_msg_safety("CruiseControl", self.ALT_MAIN_BUS, values)


class TestSubaruStockLongitudinalSafetyBase(TestSubaruSafetyBase):
  def _cancel_msg(self, cancel, cruise_throttle=0):
    values = {"Cruise_Cancel": cancel, "Cruise_Throttle": cruise_throttle}
    return self.packer.make_can_msg_safety("ES_Distance", self.ALT_MAIN_BUS, values)

  def test_cancel_message(self):
    # test that we can only send the cancel message (ES_Distance) with inactive throttle (1818) and Cruise_Cancel=1
    for cancel in [True, False]:
      self._generic_limit_safety_check(partial(self._cancel_msg, cancel), self.INACTIVE_GAS, self.INACTIVE_GAS, 0, 2**12, 1, self.INACTIVE_GAS, cancel)


class TestSubaruTorqueSafetyBase(TestSubaruSafetyBase, common.DriverTorqueSteeringSafetyTest, common.SteerRequestCutSafetyTest):
  MAX_RATE_UP = 50
  MAX_RATE_DOWN = 70
  MAX_TORQUE_LOOKUP = [0], [2047]

  # Safety around steering req bit
  MIN_VALID_STEERING_FRAMES = 7
  MAX_INVALID_STEERING_FRAMES = 1
  STEER_STEP = 2

  def _torque_cmd_msg(self, torque, steer_req=1):
    values = {"LKAS_Output": torque, "LKAS_Request": steer_req}
    return self.packer.make_can_msg_safety("ES_LKAS", SUBARU_MAIN_BUS, values)


class TestSubaruGen1TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruTorqueSafetyBase):
  TX_MSGS = lkas_tx_msgs(SUBARU_MAIN_BUS)


class TestSubaruGen2TorqueSafetyBase(TestSubaruTorqueSafetyBase):
  ALT_MAIN_BUS = SUBARU_ALT_BUS

  MAX_RATE_UP = 40
  MAX_RATE_DOWN = 40
  MAX_TORQUE_LOOKUP = [0], [1000]


class TestSubaruGen2TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruGen2TorqueSafetyBase):
  SAFETY_PARAM = SubaruSafetyFlags.GEN2

  TX_MSGS = lkas_tx_msgs(SUBARU_ALT_BUS)


class TestSubaruGen1LongitudinalSafety(TestSubaruTorqueSafetyBase, common.LongitudinalGasBrakeSafetyTest):
  SAFETY_PARAM = SubaruSafetyFlags.LONG

  LONG_MSGS = [SubaruMsg.ES_Brake, SubaruMsg.ES_Distance, SubaruMsg.ES_Status]
  TX_MSGS = lkas_tx_msgs(SUBARU_MAIN_BUS) + [[SubaruMsg.ES_Brake, SUBARU_MAIN_BUS], [SubaruMsg.ES_Status, SUBARU_MAIN_BUS]]
  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (*TestSubaruSafetyBase.RELAY_MALFUNCTION_ADDRS[SUBARU_MAIN_BUS], *LONG_MSGS)}
  FWD_BLACKLISTED_ADDRS = {SUBARU_CAM_BUS: fwd_blacklisted_addr()[SUBARU_CAM_BUS] + LONG_MSGS}

  # as in modes/subaru.h. The generic tests run at a standstill
  GAS_LOOKUP = [0., 6.5, 13.5], [2618., 3006., 4100.]
  BRAKE_LOOKUP = [5., 10., 35.], [595., 566., 505.]
  MIN_GAS = 808
  MAX_GAS = int(np.interp(1., *GAS_LOOKUP))
  MAX_POSSIBLE_GAS = 2**13
  MAX_BRAKE = 595
  MAX_POSSIBLE_BRAKE = 2**16
  MAX_RPM = 3600
  MAX_POSSIBLE_RPM = 2**13

  def _send_brake_msg(self, brake):
    return self.packer.make_can_msg_safety("ES_Brake", SUBARU_MAIN_BUS, {"Brake_Pressure": brake})

  def _send_gas_msg(self, gas):
    return self.packer.make_can_msg_safety("ES_Distance", SUBARU_MAIN_BUS, {"Cruise_Throttle": gas})

  def _send_rpm_msg(self, rpm):
    return self.packer.make_can_msg_safety("ES_Status", SUBARU_MAIN_BUS, {"Cruise_RPM": rpm})

  def _set_speed(self, *speeds):
    """m/s, all of the samples the panda looks back at. Returns them as it reads them, 0.057 km/h a count"""
    for i in range(6):
      self.assertTrue(self._rx(self._speed_msg(speeds[i % len(speeds)])))
    return [round(round(v * CV.MS_TO_KPH / 0.057) * 0.057 * CV.KPH_TO_MS, 3) for v in speeds]

  def test_rpm_safety_check(self):
    self._generic_limit_safety_check(self._send_rpm_msg, 0, self.MAX_RPM, 0, self.MAX_POSSIBLE_RPM, 1)

  def test_limits_follow_the_speed(self):
    for speeds in ((0.,), (3.,), (5.,), (6.5,), (10.,), (13.,), (20.,), (30.,), (36.,), (50.,), (9., 12.), (20., 26.)):
      with self.subTest(speeds=speeds):
        self.safety.set_controls_allowed(True)
        seen = self._set_speed(*speeds)
        # each by the recent speed that allows more, and one m/s beyond it
        gas, brake = int(np.interp(max(seen) + 1., *self.GAS_LOOKUP)), int(np.interp(min(seen) - 1., *self.BRAKE_LOOKUP))
        self.assertTrue(self._tx(self._send_gas_msg(gas)))
        self.assertFalse(self._tx(self._send_gas_msg(gas + 2)))  # 2: the car's speed is a rounded number
        self.assertTrue(self._tx(self._send_brake_msg(brake)))
        self.assertFalse(self._tx(self._send_brake_msg(brake + 2)))

  def test_the_limits_mean_what_they_say(self):
    # what a Crosstrek does with them: counts over the throttle that holds the speed, brake counts plus what it loses by itself
    hold = [0.3, 1.8, 3.4, 5.7, 8.3, 11.5, 14.5, 17.8, 20.5, 23.3, 26.4, 29.9, 33.2], \
           [1792, 1840, 1959, 2141, 2141, 2242, 2309, 2369, 2468, 2642, 2769, 2797, 3025]
    coast = [5., 7., 9., 12., 16., 20., 24., 28.], [0.28, 0.33, 0.40, 0.44, 0.44, 0.52, 0.55, 0.62]
    for speed in np.arange(5., 28., 0.5):
      self.assertLess(np.interp(speed, *self.BRAKE_LOOKUP) / 185. + np.interp(speed, *coast), 3.51)
    for speed in np.arange(0.3, 33., 0.5):
      self.assertGreater(np.interp(speed, *self.GAS_LOOKUP), np.interp(speed, *hold) + 500, "there is something left to speed up with")


class TestSubaruGen1SteeringAloneSafety(TestSubaruGen1TorqueStockLongitudinalSafety):
  """Steering with cruise off, while the main switch is on and openpilot says it steers. Everything else is as without it."""
  SAFETY_PARAM = SubaruSafetyFlags.STEERING_ALONE

  def setUp(self):
    super().setUp()
    self.safety.safety_heartbeat_steering(False)
    self.addCleanup(self.safety.safety_heartbeat_steering, False)

  def _main_msg(self, main, cruise=False):
    return self.packer.make_can_msg_safety("CruiseControl", self.ALT_MAIN_BUS, {"Cruise_On": main, "Cruise_Activated": cruise})

  def _the_car_talks(self, main=True):
    for _ in range(6):
      for msg in (self._main_msg(main), self._speed_msg(50), self._user_brake_msg(False), self._user_gas_msg(0), self._torque_driver_msg(0)):
        self._rx(msg)

  def _may_steer(self):
    self._set_prev_torque(0)
    return bool(self._tx(self._torque_cmd_msg(self.MAX_RATE_UP)))

  def test_needs_the_flag_the_main_switch_and_openpilot(self):
    for param in (0, SubaruSafetyFlags.STEERING_ALONE, SubaruSafetyFlags.LONG, SubaruSafetyFlags.LONG | SubaruSafetyFlags.STEERING_ALONE,
                  SubaruSafetyFlags.GEN2 | SubaruSafetyFlags.STEERING_ALONE):
      for main in (False, True):
        for steering in (False, True):
          with self.subTest(param=param, main=main, steering=steering):
            self.safety.set_safety_hooks(self.SAFETY_MODEL, param)
            self.safety.init_tests()
            self.safety.safety_heartbeat_steering(steering)
            self._the_car_talks(main)
            flag = bool(param & SubaruSafetyFlags.STEERING_ALONE) and not param & SubaruSafetyFlags.GEN2
            self.assertEqual(self._may_steer(), flag and main and steering)

  def test_the_brake_pedal_and_the_gas_leave_it_on(self):
    self.safety.safety_heartbeat_steering(True)
    self._the_car_talks()
    self._rx(self._main_msg(True, cruise=True))
    self.assertTrue(self.safety.get_controls_allowed())
    self._rx(self._user_brake_msg(True))
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertTrue(self._may_steer())
    self._rx(self._user_brake_msg(False))
    self._rx(self._user_gas_msg(20))
    self.assertTrue(self._may_steer())
    self._rx(self._main_msg(False))
    self.assertFalse(self._may_steer(), "the main switch ends it")

  def test_never_the_gas_or_the_brakes(self):
    self.safety.set_safety_hooks(self.SAFETY_MODEL, SubaruSafetyFlags.LONG | SubaruSafetyFlags.STEERING_ALONE)
    self.safety.init_tests()
    self.safety.safety_heartbeat_steering(True)
    self._the_car_talks()
    self.assertTrue(self._may_steer())
    for name, values in (("ES_Brake", {"Brake_Pressure": 1}), ("ES_Distance", {"Cruise_Throttle": 1900}), ("ES_Distance", {"Cruise_Throttle": 808}),
                         ("ES_Status", {"Cruise_RPM": 1000})):
      self.assertFalse(self._tx(self.packer.make_can_msg_safety(name, SUBARU_MAIN_BUS, values)), (name, values))
    self.assertFalse(self.safety.get_longitudinal_allowed())
    self.assertFalse(self.safety.get_controls_allowed())

  def test_the_limits_on_torque_are_the_same(self):
    self.safety.safety_heartbeat_steering(True)
    self._the_car_talks()
    self._set_prev_torque(0)
    self.assertFalse(self._tx(self._torque_cmd_msg(self.MAX_RATE_UP + 1)))
    self.assertTrue(self._may_steer())
    self._set_prev_torque(2047)
    self.assertFalse(self._tx(self._torque_cmd_msg(2048)))
    self._set_prev_torque(1000)
    self.assertFalse(self._tx(self._torque_cmd_msg(1000, steer_req=0)), "a request cut too soon")

  def test_needs_the_cars_messages(self):
    self.safety.safety_heartbeat_steering(True)
    self._the_car_talks()
    self.assertTrue(self._may_steer())
    self.safety.set_timer(3_000_000)
    self.safety.safety_tick()  # nothing heard for 3 s
    self.assertFalse(self._may_steer())
    self._the_car_talks()
    self.safety.safety_tick()
    self.assertTrue(self._may_steer())
    msg = self._speed_msg(50)
    msg[0].data[0] ^= 0xFF  # a checksum that is wrong
    self._rx(msg)
    self.assertFalse(self._may_steer())
    self.safety.set_timer(0)

  def test_another_mode_does_not_inherit_it(self):
    self.safety.safety_heartbeat_steering(True)
    for copy in (self.safety.safety_a, self.safety.safety_b):
      self.assertTrue(copy.setup.steering_alone)
    self.safety.set_safety_hooks(CarParams.SafetyModel.toyota, 73)
    for copy in (self.safety.safety_a, self.safety.safety_b):
      self.assertFalse(copy.setup.steering_alone)


class TestSubaruGen1LongitudinalSteeringAloneSafety(TestSubaruGen1LongitudinalSafety):
  """All of the limits on gas and brakes with steering alone allowed as well"""
  SAFETY_PARAM = SubaruSafetyFlags.LONG | SubaruSafetyFlags.STEERING_ALONE


class TestSubaruAngleSafetyBase(TestSubaruSafetyBase, common.AngleSteeringSafetyTest):
  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS_ANGLE, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State,
                                               SubaruMsg.ES_Infotainment),
                             SUBARU_CAM_BUS: (SubaruMsg.Dashlights,)}
  FWD_BLACKLISTED_ADDRS = {SUBARU_CAM_BUS: list(RELAY_MALFUNCTION_ADDRS[SUBARU_MAIN_BUS]), SUBARU_MAIN_BUS: [SubaruMsg.Dashlights]}
  TX_MSGS = [[addr, SUBARU_MAIN_BUS] for addr in RELAY_MALFUNCTION_ADDRS[SUBARU_MAIN_BUS]] + [[SubaruMsg.Dashlights, SUBARU_CAM_BUS]]

  ES_STATUS_BUS = SUBARU_CAM_BUS

  STEER_ANGLE_MAX = 190
  DEG_TO_CAN = 100

  LATERAL_FREQUENCY = 50  # Hz

  cnt_angle_cmd = 0

  def setUp(self):
    super().setUp()
    cp = get_safety_CP()
    self.VM = VehicleModel(cp)
    self.limits = CarControllerParams(cp)

  def _get_steer_cmd_angle_max(self, speed):
    return get_max_angle_vm(max(speed, 1), self.VM, self.limits)

  def _angle_cmd_msg(self, angle, enabled, increment_timer=True):
    if increment_timer:
      self.safety.set_timer(self.cnt_angle_cmd * int(1e6 / self.LATERAL_FREQUENCY))
      self.__class__.cnt_angle_cmd += 1
    values = {"LKAS_Output": angle, "LKAS_Request": enabled}
    return self.packer.make_can_msg_safety("ES_LKAS_ANGLE", SUBARU_MAIN_BUS, values)

  def _angle_meas_msg(self, angle):
    values = {"Steering_Angle": angle}
    return self.packer.make_can_msg_safety("Steering_2", SUBARU_MAIN_BUS, values)

  def _pcm_status_msg(self, enable):
    values = {"Cruise_Activated": enable}
    return self.packer.make_can_msg_safety("ES_Status", self.ES_STATUS_BUS, values)

  def test_angle_cmd_when_enabled(self):
    # lateral accel and jerk limits, safety allows one CAN unit of tolerance. the angle limit doesn't fit in the message below 4 m/s
    for speed in np.linspace(4, 40, 100):
      self._reset_speed_measurement(speed + 1)
      speed = max(self.safety.get_vehicle_speed_min() - 1, 1)  # safety fudges the speed
      max_angle = int(get_max_angle_vm(speed, self.VM, self.limits) * self.DEG_TO_CAN + 1)
      max_delta = int(get_max_angle_delta_vm(speed, self.VM, self.limits) * self.DEG_TO_CAN + 1)

      for last, limit in ((max_angle, max_angle), (0, max_delta)):
        for sign in (-1, 1):
          for over in (0, 1):
            self.safety.set_controls_allowed(True)
            self.safety.set_desired_angle_last(sign * last)
            self.assertEqual(not over, self._tx(self._angle_cmd_msg(sign * (limit + over) / self.DEG_TO_CAN, True)))

  def test_angle_cmd_past_max_angle(self):
    # the wheel turns further than the max angle, safety allows one CAN unit of tolerance
    for sign in (-1, 1):
      self._reset_angle_measurement(sign * 400)
      for over in (0, 1):
        angle = self.STEER_ANGLE_MAX + (1 + over) / self.DEG_TO_CAN
        self.assertEqual(not over, self._tx(self._angle_cmd_msg(sign * angle, False)))

  def test_dashlights(self):
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      self.assertTrue(self._tx(self.packer.make_can_msg_safety("Dashlights", SUBARU_CAM_BUS, {})))


class TestSubaruGen1AngleSafety(TestSubaruAngleSafetyBase):
  SAFETY_PARAM = SubaruSafetyFlags.LKAS_ANGLE


class TestSubaruGen2AngleSafety(TestSubaruAngleSafetyBase):
  ALT_MAIN_BUS = SUBARU_ALT_BUS
  ES_STATUS_BUS = SUBARU_ALT_BUS
  SAFETY_PARAM = SubaruSafetyFlags.GEN2 | SubaruSafetyFlags.LKAS_ANGLE


if __name__ == "__main__":
  unittest.main()
