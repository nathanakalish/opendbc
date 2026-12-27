"""Keeps the power steering from faulting.

It stops taking torque, usually for 4-24 s, when it is asked for some with the wheel past 90 deg or turning too fast. In 799 minutes of recorded steering that
happened 41 times:
- 35 times with the wheel past 90 deg, out of the 106 times it went there with steering on, never sooner than 0.26 s after it did. So the outward torque fades
  over ANGLE_TAPER_BP, going by where the wheel will be ANGLE_LOOKAHEAD_T from now, and without hands on it the wheel settles short of 90. Past ANGLE_OFF,
  where only the driver takes it, there is no torque at all until it is back inside ANGLE_ON.
- 6 times below that, always with the wheel at least 7 deg further than 0.5 s before and no frame without a request in between. One frame without a request
  starts the count over. The rule in ../carcontroller.py waits for 7 frames in a row above 25 deg/s, and a wheel turning at about 25 deg/s keeps starting that
  over. This one goes by the distance.

It only ever takes torque away.
"""
from collections import deque

import numpy as np

STEER_DT = 0.02  # s, a steering frame

# In simulation a narrower or later fade makes the wheel hunt: 1-4 deg with these, up to 60 with 81-89 and without looking ahead
ANGLE_TAPER_BP = [70.0, 89.0]  # deg: all of the outward torque, none
ANGLE_LOOKAHEAD_T = 0.3  # s
RATE_RC = 0.05  # s
ANGLE_OFF = 89.0  # deg
ANGLE_ON = 84.0  # deg

MOVE_MAX = 6.0  # deg
MOVE_FRAMES = 25  # request frames
MIN_REQUEST_FRAMES = 7  # between two cuts, as the panda has it (min_valid_request_frames)


class SteerGuard:
  """update() once per steering frame, then the rest."""
  def __init__(self, steer_max: int):
    self.steer_max = steer_max
    self.angle: float | None = None
    self.rate = 0.0
    self.past_limit = False  # no torque and no request: the panda takes that at any time
    self.request_frames = 0
    self.angles: deque = deque(maxlen=MOVE_FRAMES + 1)

  def update(self, angle: float) -> None:
    if not np.isfinite(angle):
      return
    if self.angle is not None:
      self.rate += ((angle - self.angle) / STEER_DT - self.rate) * STEER_DT / (RATE_RC + STEER_DT)
    self.angle = angle
    if abs(angle) >= ANGLE_OFF:
      self.past_limit = True
    elif abs(angle) < ANGLE_ON:
      self.past_limit = False

  def limit_torque(self, torque: int) -> int:
    """Torque and angle have the same sign when the torque turns the wheel further out. On the way back in, it keeps all of it."""
    if self.angle is None or torque * self.angle <= 0:
      return torque
    side = 1.0 if self.angle > 0 else -1.0
    ahead = abs(self.angle) + max(side * self.rate, 0.0) * ANGLE_LOOKAHEAD_T
    limit = int(self.steer_max * float(np.interp(ahead, ANGLE_TAPER_BP, [1.0, 0.0])))
    return max(-limit, min(torque, limit))

  def update_request(self, request: bool) -> bool:
    """The request bit for this frame. Last, once per steering frame."""
    if request:
      self.angles.append(self.angle)
      if self.request_frames >= MIN_REQUEST_FRAMES and abs(self.angles[-1] - self.angles[0]) >= MOVE_MAX:
        request = False
    if request:
      self.request_frames += 1
    else:
      self.request_frames = 0
      self.angles.clear()
    return request
