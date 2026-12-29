#ifndef SAFETY_MODES_SUBARU_H
#define SAFETY_MODES_SUBARU_H

#include "opendbc/safety/declarations.h"

#define SUBARU_STEERING_LIMITS_GENERATOR(steer_max, rate_up, rate_down)               \
  {                                                                                   \
    .max_torque = (steer_max),                                                        \
    .max_rt_delta = 940,                                                              \
    .max_rate_up = (rate_up),                                                         \
    .max_rate_down = (rate_down),                                                     \
    .driver_torque_multiplier = 50,                                                   \
    .driver_torque_allowance = 60,                                                    \
    .type = TorqueDriverLimited,                                                      \
    /* the EPS will temporary fault if the steering rate is too high, so we cut the   \
       the steering torque every 7 frames for 1 frame if the steering rate is high */ \
    .min_valid_request_frames = 7,                                                    \
    .max_invalid_request_frames = 1,                                                  \
    .min_valid_request_rt_interval = 144000,  /* 10% tolerance */                     \
    .has_steer_req_tolerance = true,                                                  \
  }

#define MSG_SUBARU_Brake_Status          0x13cU
#define MSG_SUBARU_CruiseControl         0x240U
#define MSG_SUBARU_Throttle              0x40U
#define MSG_SUBARU_Steering_Torque       0x119U
#define MSG_SUBARU_Steering_2            0x11aU
#define MSG_SUBARU_Wheel_Speeds          0x13aU

#define MSG_SUBARU_ES_LKAS               0x122U
#define MSG_SUBARU_ES_LKAS_ANGLE         0x124U
#define MSG_SUBARU_ES_Brake              0x220U
#define MSG_SUBARU_ES_Distance           0x221U
#define MSG_SUBARU_ES_Status             0x222U
#define MSG_SUBARU_ES_DashStatus         0x321U
#define MSG_SUBARU_ES_LKAS_State         0x322U
#define MSG_SUBARU_ES_Infotainment       0x323U
#define MSG_SUBARU_Dashlights            0x390U

#define SUBARU_MAIN_BUS 0U
#define SUBARU_ALT_BUS  1U
#define SUBARU_CAM_BUS  2U

#define SUBARU_BASE_TX_MSGS(alt_bus, lkas_msg) \
  {(lkas_msg),                   SUBARU_MAIN_BUS, 8, .check_relay = true},  \
  {MSG_SUBARU_ES_DashStatus,     SUBARU_MAIN_BUS, 8, .check_relay = true},  \
  {MSG_SUBARU_ES_LKAS_State,     SUBARU_MAIN_BUS, 8, .check_relay = true},  \
  {MSG_SUBARU_ES_Infotainment,   SUBARU_MAIN_BUS, 8, .check_relay = true},  \

#define SUBARU_COMMON_TX_MSGS(alt_bus) \
  {MSG_SUBARU_ES_Distance, (alt_bus), 8, .check_relay = false}, \

#define SUBARU_LONG_TX_MSGS_COMMON \
  {MSG_SUBARU_ES_Distance, SUBARU_MAIN_BUS, 8, .check_relay = true}, \
  {MSG_SUBARU_ES_Brake,    SUBARU_MAIN_BUS, 8, .check_relay = true}, \
  {MSG_SUBARU_ES_Status,   SUBARU_MAIN_BUS, 8, .check_relay = true}, \

#define SUBARU_COMMON_RX_CHECKS(alt_bus, cruise_msg, cruise_bus)                                                                                 \
  {.msg = {{MSG_SUBARU_Throttle,        SUBARU_MAIN_BUS, 8, 100U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}}, \
  {.msg = {{MSG_SUBARU_Steering_Torque, SUBARU_MAIN_BUS, 8, 50U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  \
  {.msg = {{MSG_SUBARU_Wheel_Speeds,    (alt_bus),       8, 50U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  \
  {.msg = {{MSG_SUBARU_Brake_Status,    (alt_bus),       8, 50U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  \
  {.msg = {{(cruise_msg),               (cruise_bus),    8, 20U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  \

#define SUBARU_LKAS_ANGLE_RX_CHECKS(alt_bus, cruise_bus) \
  SUBARU_COMMON_RX_CHECKS(alt_bus, MSG_SUBARU_ES_Status, cruise_bus) \
  {.msg = {{MSG_SUBARU_Steering_2,      SUBARU_MAIN_BUS, 8, 50U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  \

static uint32_t subaru_get_checksum(const CANPacket_t *msg) {
  return (uint8_t)msg->data[0];
}

static uint8_t subaru_get_counter(const CANPacket_t *msg) {
  return (uint8_t)(msg->data[1] & 0xFU);
}

static uint32_t subaru_compute_checksum(const CANPacket_t *msg) {
  uint32_t len = GET_LEN(msg);
  uint8_t checksum = (uint8_t)(msg->addr) + (uint8_t)((unsigned int)(msg->addr) >> 8U);
  for (uint32_t i = 1U; i < len; i++) {
    checksum += (uint8_t)msg->data[i];
  }
  return checksum;
}

static void subaru_rx_hook(const CANPacket_t *msg) {
  const unsigned int alt_main_bus = safety_setup.subaru_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;

  if (msg_matches(msg, MSG_SUBARU_Steering_Torque, SUBARU_MAIN_BUS)) {
    int torque_driver_new = -1 * to_signed((GET_BYTES_LE(msg, 0, 4) >> 16) & 0x7FFU, 11);
    update_sample(&safety.torque_driver, torque_driver_new);
  }

  if (msg_matches(msg, MSG_SUBARU_Steering_2, SUBARU_MAIN_BUS)) {
    int angle_meas_new = -1 * to_signed(GET_BYTES_LE(msg, 3, 3) & 0x1FFFFU, 17);
    update_sample(&safety.angle_meas, angle_meas_new);
  }

  // enter controls on rising edge of ACC, exit controls on ACC off
  if (msg->addr == MSG_SUBARU_ES_Status) {
    bool cruise_engaged = GET_BIT(msg, 29U);
    pcm_cruise_check(cruise_engaged);
  }
  if (msg_matches(msg, MSG_SUBARU_CruiseControl, alt_main_bus)) {
    bool cruise_engaged = GET_BIT(msg, 41U);
    pcm_cruise_check(cruise_engaged);
    safety.acc_main_on = GET_BIT(msg, 40U);
  }

  // update vehicle moving with any non-zero wheel speed
  if (msg_matches(msg, MSG_SUBARU_Wheel_Speeds, alt_main_bus)) {
    uint32_t fr = (GET_BYTES_LE(msg, 1, 3) >> 4) & 0x1FFFU;
    uint32_t rr = (GET_BYTES_LE(msg, 3, 3) >> 1) & 0x1FFFU;
    uint32_t rl = (GET_BYTES_LE(msg, 4, 3) >> 6) & 0x1FFFU;
    uint32_t fl = (GET_BYTES_LE(msg, 6, 2) >> 3) & 0x1FFFU;

    safety.vehicle_moving = (fr | rr | rl | fl) != 0U;

    uint32_t speed_sum = fr + rr + rl + fl;
    UPDATE_VEHICLE_SPEED((float)speed_sum / 4.0f * 0.057f * KPH_TO_MS);
  }

  if (msg_matches(msg, MSG_SUBARU_Brake_Status, alt_main_bus)) {
    safety.brake_pressed = GET_BIT(msg, 62U);
  }

  if (msg_matches(msg, MSG_SUBARU_Throttle, SUBARU_MAIN_BUS)) {
    safety.gas_pressed = msg->data[4] != 0U;
  }
}

static bool subaru_tx_hook(const CANPacket_t *msg) {
  const TorqueSteeringLimits SUBARU_STEERING_LIMITS      = SUBARU_STEERING_LIMITS_GENERATOR(2047, 50, 70);
  const TorqueSteeringLimits SUBARU_GEN2_STEERING_LIMITS = SUBARU_STEERING_LIMITS_GENERATOR(1000, 40, 40);

  // The same throttle is a different acceleration at every speed, because the throttle needed merely to hold a speed rises with it: a flat limit is far too
  // loose from a standstill and too tight on the highway. So is the brake's, because the car slows by itself, and more so the faster it goes. These curves are
  // 2 m/s^2 and -3.5 m/s^2 on a Crosstrek, the car openpilot longitudinal is for.
  // The panda reads them one m/s to the loose side of its recent speeds: a frame over the limit is dropped, not trimmed, so a command that was right for the
  // speed openpilot saw must pass
  const struct lookup_t SUBARU_MAX_GAS = {
    {0.f, 6.5f, 13.5f},
    {2618.f, 3006.f, 4100.f},
  };
  const struct lookup_t SUBARU_MAX_BRAKE = {
    {5.f, 10.f, 35.f},
    {595.f, 566.f, 505.f},
  };
  const float speed_max = vehicle_speed_ms(safety.vehicle_speed.max) + 1.0f;
  const float speed_min = vehicle_speed_ms(safety.vehicle_speed.min) - 1.0f;

  const LongitudinalLimits SUBARU_LONG_LIMITS = {
    .min_gas = 808,       // appears to be engine braking
    .max_gas = (int)safety_interpolate(SUBARU_MAX_GAS, speed_max),
    .inactive_gas = 1818,  // this is zero acceleration
    .max_brake = (int)safety_interpolate(SUBARU_MAX_BRAKE, speed_min),

    .min_transmission_rpm = 0,
    .max_transmission_rpm = 3600,
  };

  bool tx = true;
  bool violation = false;

  // angle steer cmd checks
  if (msg->addr == MSG_SUBARU_ES_LKAS_ANGLE) {
    const AngleSteeringLimits SUBARU_ANGLE_STEERING_LIMITS = {
      .max_angle = 19000,  // 190 deg, EPS stops following and faults above ~200
      .angle_deg_to_can = 100.0f,
      .frequency = 50U,
    };

    // NOTE: based off the Crosstrek 2024-25 to match openpilot
    const AngleSteeringParams SUBARU_STEERING_PARAMS = {
      .slip_factor = -0.0006281955319491566f,  // calc_slip_factor(VM)
      .steer_ratio = 13.0f,
      .wheelbase = 2.67f,
    };

    int desired_angle = -1 * to_signed(GET_BYTES_LE(msg, 5, 3) & 0x1FFFFU, 17);
    bool steer_req = GET_BIT(msg, 12U);

    violation = steer_angle_cmd_checks_vm(desired_angle, steer_req, SUBARU_ANGLE_STEERING_LIMITS, SUBARU_STEERING_PARAMS);
  }

  // steer cmd checks
  if (msg->addr == MSG_SUBARU_ES_LKAS) {
    int desired_torque = -1 * to_signed((GET_BYTES_LE(msg, 0, 4) >> 16) & 0x1FFFU, 13);

    bool steer_req = GET_BIT(msg, 29U);

    const TorqueSteeringLimits limits = safety_setup.subaru_gen2 ? SUBARU_GEN2_STEERING_LIMITS : SUBARU_STEERING_LIMITS;
    violation = steer_torque_cmd_checks(desired_torque, steer_req, limits);
  }

  // check es_brake brake_pressure limits
  if (msg->addr == MSG_SUBARU_ES_Brake) {
    int es_brake_pressure = (int)GET_BYTES_LE(msg, 2, 2);
    violation = longitudinal_brake_checks(es_brake_pressure, SUBARU_LONG_LIMITS);
  }

  // check es_distance cruise_throttle limits
  if (msg->addr == MSG_SUBARU_ES_Distance) {
    uint32_t cruise_throttle = GET_BYTES_LE(msg, 2, 2) & 0x1FFFU;
    bool cruise_cancel = GET_BIT(msg, 56U);

    if (safety_setup.subaru_longitudinal) {
      violation = longitudinal_gas_checks((int)cruise_throttle, SUBARU_LONG_LIMITS);
    } else {
      // If openpilot is not controlling long, only allow ES_Distance for cruise cancel requests,
      // (when Cruise_Cancel is true, and Cruise_Throttle is inactive)
      violation = (cruise_throttle != (uint32_t)SUBARU_LONG_LIMITS.inactive_gas) || !cruise_cancel;
    }
  }

  // check es_status transmission_rpm limits
  if (msg->addr == MSG_SUBARU_ES_Status) {
    uint32_t transmission_rpm = GET_BYTES_LE(msg, 2, 2) & 0x1FFFU;
    violation = longitudinal_transmission_rpm_checks((int)transmission_rpm, SUBARU_LONG_LIMITS);
  }

  if (violation) {
    tx = false;
  }

  return tx;
}

static safety_config subaru_init(uint16_t param) {
  static const CanMsg SUBARU_TX_MSGS[] = {
    SUBARU_BASE_TX_MSGS(SUBARU_MAIN_BUS, MSG_SUBARU_ES_LKAS)
    SUBARU_COMMON_TX_MSGS(SUBARU_MAIN_BUS)
  };

  static const CanMsg SUBARU_LONG_TX_MSGS[] = {
    SUBARU_BASE_TX_MSGS(SUBARU_MAIN_BUS, MSG_SUBARU_ES_LKAS)
    SUBARU_LONG_TX_MSGS_COMMON
  };

  static const CanMsg SUBARU_GEN2_TX_MSGS[] = {
    SUBARU_BASE_TX_MSGS(SUBARU_ALT_BUS, MSG_SUBARU_ES_LKAS)
    SUBARU_COMMON_TX_MSGS(SUBARU_ALT_BUS)
  };

  const uint16_t SUBARU_PARAM_GEN2 = 1;

  safety_setup.subaru_gen2 = GET_FLAG(param, SUBARU_PARAM_GEN2);

  // both only for SUBARU_IMPREZA_2020: LONG is set in opendbc/car/subaru/interface.py, STEERING_ALONE by openpilot when its setting is on
  const uint16_t SUBARU_PARAM_STEERING_ALONE = 256;
  safety_setup.steering_alone = GET_FLAG(param, SUBARU_PARAM_STEERING_ALONE) && !safety_setup.subaru_gen2;

  safety_setup.subaru_longitudinal = false;
#ifdef ALLOW_DEBUG
  const uint16_t SUBARU_PARAM_LONGITUDINAL = 2;
  safety_setup.subaru_longitudinal = GET_FLAG(param, SUBARU_PARAM_LONGITUDINAL) && !safety_setup.subaru_gen2;
#endif

  safety_config ret;
  if (safety_setup.subaru_gen2) {
    static const RxCheck subaru_gen2_rx_checks[] = {
      SUBARU_COMMON_RX_CHECKS(SUBARU_ALT_BUS, MSG_SUBARU_CruiseControl, SUBARU_ALT_BUS)
    };
    ret = BUILD_SAFETY_CFG(subaru_gen2_rx_checks, SUBARU_GEN2_TX_MSGS);
  } else {
    static const RxCheck subaru_rx_checks[] = {
      SUBARU_COMMON_RX_CHECKS(SUBARU_MAIN_BUS, MSG_SUBARU_CruiseControl, SUBARU_MAIN_BUS)
    };
    ret = safety_setup.subaru_longitudinal ? BUILD_SAFETY_CFG(subaru_rx_checks, SUBARU_LONG_TX_MSGS) : \
                                             BUILD_SAFETY_CFG(subaru_rx_checks, SUBARU_TX_MSGS);
  }

#ifdef ALLOW_DEBUG
  const uint16_t SUBARU_PARAM_LKAS_ANGLE = 8;
  if (GET_FLAG(param, SUBARU_PARAM_LKAS_ANGLE)) {
    static const CanMsg SUBARU_LKAS_ANGLE_TX_MSGS[] = {
      SUBARU_BASE_TX_MSGS(SUBARU_MAIN_BUS, MSG_SUBARU_ES_LKAS_ANGLE)
      {MSG_SUBARU_Dashlights, SUBARU_CAM_BUS, 8, .check_relay = true},  // an open seatbelt cancels cruise
    };
    static const RxCheck subaru_lkas_angle_rx_checks[] = {
      SUBARU_LKAS_ANGLE_RX_CHECKS(SUBARU_MAIN_BUS, SUBARU_CAM_BUS)
    };
    static const RxCheck subaru_lkas_angle_gen2_rx_checks[] = {
      SUBARU_LKAS_ANGLE_RX_CHECKS(SUBARU_ALT_BUS, SUBARU_ALT_BUS)
    };
    ret = safety_setup.subaru_gen2 ? BUILD_SAFETY_CFG(subaru_lkas_angle_gen2_rx_checks, SUBARU_LKAS_ANGLE_TX_MSGS) :
                                     BUILD_SAFETY_CFG(subaru_lkas_angle_rx_checks, SUBARU_LKAS_ANGLE_TX_MSGS);
  }
#endif
  return ret;
}

static const safety_hooks subaru_hooks = {
  .init = subaru_init,
  .rx = subaru_rx_hook,
  .tx = subaru_tx_hook,
  .get_counter = subaru_get_counter,
  .get_checksum = subaru_get_checksum,
  .compute_checksum = subaru_compute_checksum,
};

#endif  // SAFETY_MODES_SUBARU_H
