"""Astralpilot's own driving for one car: SUBARU_IMPREZA_2020, the Impreza 2020-22 and Crosstrek 2020-23 with EyeSight and torque steering.

The numbers in here were measured on a Crosstrek. They describe its engine, gearbox, brakes and power steering, so nothing in this folder may act on another
car: ../interface.py uses it for this fingerprint only, and tests/test_impreza_2020.py holds it to that.

  steer_guard.py    keeps the power steering from faulting
  gas_brake.py      a wanted acceleration as throttle, CVT speed and brake pressure
  low_set_speed.py  set speeds under the camera's 20 mph
  cruise_taps.py    raises the car's own set speed to openpilot's
  carstate.py       what the car says beyond what comma reads: a foot resting on the brake, paddle taps, the lane keep button, brakes that don't answer
  carcontroller.py  puts it together, messages.py has the frames
"""
