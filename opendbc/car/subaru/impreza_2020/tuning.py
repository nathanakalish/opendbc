"""What was measured on the car: a 2021 Crosstrek Sport. m/s, m/s^2 and seconds; counts are the numbers EyeSight sends."""


class Steering:
  """For comma's torque controller, from five drives. The table comma has for this car says 2.61 / 0.15, which would leave the feedforward a quarter short."""
  LAT_ACCEL_FACTOR = 1.9  # m/s^2 at full torque
  FRICTION = 0.16  # m/s^2


class GasBrake:
  ACCEL_MIN = -3.5
  # What a request to speed up is capped at, and what the throttle ceiling below and the panda allow
  ACCEL_MAX = 2.0

  # ***** throttle *****
  THROTTLE_MIN = 808  # shut
  # Inactive, and the bottom of the open throttle: the camera sends THROTTLE_MIN or at least this, never anything between
  THROTTLE_INACTIVE = 1818
  # The count for ACCEL_MAX by speed, fitted against the car's accelerometer so that slopes don't bias it. A flat ceiling can't bound the acceleration: the
  # throttle needed merely to hold a speed rises with it. The panda has the same curve (SUBARU_MAX_GAS in opendbc/safety/modes/subaru.h) and reads it one m/s
  # further along, so a command clipped here is always inside what it takes. The top is where EyeSight's own commands end.
  THROTTLE_MAX_BP = [0.0, 6.5, 13.5]
  THROTTLE_MAX_V = [2618, 3006, 4100]
  # What the camera holds a speed with, and counts per m/s^2 above that, fitted to its own commands. The two were fitted together. Below 2 m/s even the open
  # floor holds a speed or more, so there the pair is the line through what the camera's commands deliver.
  THROTTLE_BP = [0.3, 1.8, 3.4, 5.7, 8.3, 11.5, 14.5, 17.8, 20.5, 23.3, 26.4, 29.9, 33.2]
  THROTTLE_HOLD_V = [1792, 1840, 1959, 2141, 2141, 2242, 2309, 2369, 2468, 2642, 2769, 2797, 3025]
  THROTTLE_GAIN_V = [504, 552, 443, 469, 563, 734, 916, 1105, 1233, 1450, 1457, 1457, 1727]
  THROTTLE_CHORD_MIN = 0.15  # the least request a chord up from the open floor spans

  # ***** what the car does by itself *****
  # The deceleration of a shut throttle on the flat; positive at a crawl, where the torque converter pushes the car
  COAST_BP = [0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 12.0, 16.0, 20.0, 24.0, 28.0]
  COAST_V = [0.25, 0.21, -0.24, -0.28, -0.33, -0.40, -0.44, -0.44, -0.52, -0.55, -0.62]
  # The converter pushes harder than that at a walking pace. Without this a gentle stop only cancels the push, and the car rolls on. Zero at a standstill,
  # which the hold has
  CREEP_BP = [0.0, 0.3, 0.5, 1.0, 1.5]
  CREEP_V = [0.0, 0.17, 0.16, 0.07, 0.0]

  # ***** between throttle and brake *****
  # How much less the open floor decelerates than a shut throttle: that is where the brake's zero sits while the throttle is open. None below 2 m/s, where the
  # engine idles either way
  HANDOFF_BIAS = 0.13
  HANDOFF_TAPER_BP = [2.0, 3.0]
  HANDOFF_TAPER_V = [0.0, 1.0]
  # The throttle shuts only once the brake under the open one decelerates the car more than a shut one would, so the two overlap and leave no band to hunt
  # across. It never delays opening again
  HANDOFF_HYST = 0.24
  CRAWL_HYST = 0.06  # the same below 2 m/s, where there is no bias to bridge
  HANDOFF_SHUT_TIME = 1.8  # s for a shut throttle's engine braking to build
  HANDOFF_OPEN_TIME = 0.5  # s for an opened throttle's torque to come back

  # ***** CVT speed *****
  # What the camera asks for along with its throttle, and with the throttle shut
  RPM_HOLD_BP = [0.0, 0.5, 1.1, 1.8, 2.6, 5.7, 8.3, 11.5, 14.5, 17.8, 20.5, 23.3, 26.4, 29.9, 33.2]
  RPM_HOLD_V = [100, 336, 578, 907, 1061, 1094, 1202, 1221, 1265, 1349, 1435, 1592, 1756, 2006, 2146]
  RPM_PER_THROTTLE_BP = [21.5, 24.5, 27.5, 31.0]
  RPM_PER_THROTTLE_V = [0.64, 0.87, 0.92, 0.64]
  RPM_COAST_BP = [0.0, 0.22, 0.52, 1.11, 1.84, 2.58, 5.09, 11.32, 19.54, 23.87, 28.9]
  RPM_COAST_V = [100, 207, 336, 578, 907, 1061, 1073, 1108, 1128, 1369, 1614]
  RPM_STANDSTILL = 100
  RPM_MIN = 0
  RPM_MAX = 3600
  # Counts per second. Down, EyeSight stays inside this 99% of the time; up only catches a jump
  RPM_RATE_UP = 2000.0
  RPM_RATE_DOWN = 400.0

  # ***** brake *****
  BRAKE_GAIN = 185.0  # counts per m/s^2 below the brake's zero
  BRAKE_MIN = 0
  # Together with what the car loses by itself this is ACCEL_MIN at each speed, and the panda has the same curve (SUBARU_MAX_BRAKE)
  BRAKE_MAX_BP = [5.0, 10.0, 35.0]
  BRAKE_MAX_V = [595, 566, 505]
  # Less than this is drag, not deceleration. Under HANDOFF_BIAS * BRAKE_GAIN, and released only at zero: noise in the measured acceleration moves the request
  # by more than a few counts, and each crossing would be a dab
  BRAKE_DEADBAND = 22
  BRAKE_DEADBAND_RELEASE = 1
  # Taken off at speed, where the camera eases off for a gentle slowdown without braking. Gone under firm braking
  BRAKE_OFFSET_BP = [8.0, 16.0]
  BRAKE_OFFSET_V = [0.0, 25.0]
  BRAKE_OFFSET_FADE_BP = [150.0, 250.0]
  # Between about 11 and 20 mph the car brakes harder than asked: the CVT's engine braking deepens there
  BRAKE_TAPER_BP = [4.0, 5.0, 9.0, 10.0]
  BRAKE_TAPER_V = [1.0, 0.87, 0.87, 1.0]
  # The brake lamps by the camera's own rule: lit after LAMP_DELAY of real braking, dark above a crawl while the car hardly slows, as holding a speed downhill
  LAMP_ON = 80
  LAMP_OFF = 20
  LAMP_DELAY = 0.4
  LAMP_DECEL_ON = -0.7
  LAMP_DECEL_OFF = -0.4
  LAMP_CRAWL = (5.0, 6.0)  # under it the counts alone decide: to light them, to keep them lit
  # ES_Distance.Cruise_Brake_Active, split around the count the camera rests at
  BRAKE_ACTIVE_ON = 24
  BRAKE_ACTIVE_OFF = 12

  # ***** standing still *****
  # The parking brake is a lever, so brake pressure is the only hold there is. EyeSight settles at this on the flat and uphill
  HOLD_BRAKE = 304.0
  # It comes on gently where the request already holds the car, and quickly on a steep climb, where only this does
  HOLD_BRAKE_RATE_BP = [0.55, 1.05]  # m/s^2 of slope
  HOLD_BRAKE_RATE_V = [150.0, 500.0]  # counts per second
  HOLD_BRAKE_RELEASE = 1000.0  # counts per second
  HOLD_BRAKE_ROLLING = 0.3  # of that rate while the wheels still turn: building it up then was a part of the grab as the car stops. Not on a steep hill

  # The accelerometer reads zero inside about 0.15 m/s^2 and some 0.1 short beyond that
  G_SENSOR_DEADBAND = 0.10

  # ***** for openpilot's controller, set in CarParams *****
  ACTUATOR_DELAY = 0.6  # s from a throttle command to the most of its acceleration
  # Low on purpose: the tables carry most of it, and 0.6 s of delay plus a CVT makes a large one the fast way to a swing
  KI_BP = [0., 5., 35.]
  KI_V = [0.25, 0.25, 0.2]
  STOP_ACCEL = -1.45  # with the slope this holds 314 - 185 * slope counts on a descent; EyeSight has 324 - 174 * slope
