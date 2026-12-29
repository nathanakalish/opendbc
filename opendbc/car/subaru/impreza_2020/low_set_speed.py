"""A cruise set speed under 20 mph, while openpilot has the gas and brakes.

The EyeSight camera never sets less than 20 mph: SET at 12 mph gives 20, and another tap down at 20 does nothing. Only the camera has that floor. The car keeps
cruise on down to a stop, the panda doesn't look at the number, and the cluster draws the one openpilot sends in ES_DashStatus.

So a second number follows the buttons by the car's own rules, read from 1,989 recorded presses:
- SET turns cruise on at the present speed. RES turns it on at the last one, and at the present speed when the car has none (0).
- A tap is STEP, to the next multiple of it, and counts as the button comes up.
- SET with the driver on the gas and faster than the number takes the present speed, and so it does for a moment after the gas (up to 0.81 s, not from 0.92).
- Held, a button goes by 1 instead, first after 0.78 s and then every 0.75 s, and not again as it comes up. While the car's number moves the steps are copied
  from it. HOLD_FRAMES and HOLD_STEP_FRAMES are for SET held with the car's already on its floor.
While that number is under the floor it is the set speed, on the cluster too. Going back up, the car's own is ahead of it by the taps it didn't take, so it
stays in charge until the two agree or cruise is set anew. It is never above the car's own number.
"""
from opendbc.car import DT_CTRL
from opendbc.car.common.conversions import Conversions as CV

FLOOR = 20  # mph, the camera's
LOWEST = 5  # mph, as openpilot's own V_CRUISE_MIN. Set below it, or stopped, the car's 20 stays
STEP = 5  # mph
HOLD_MIN_FRAMES = round(0.45 / DT_CTRL)  # any shorter is a tap: the longest one alone in the logs was 0.44 s
HOLD_FRAMES = round(0.78 / DT_CTRL)
HOLD_STEP_FRAMES = round(0.75 / DT_CTRL)
QUIET_FRAMES = round(0.6 / DT_CTRL)  # after a button the car's number takes up to 0.3 s to follow
GAS_FRAMES = round(0.9 / DT_CTRL)  # after the gas. Too long is the safe side: it ends at the car's own number
ENGAGE_FRAMES = round(0.5 / DT_CTRL)  # cruise comes on 0.06 s after the press


def tapped(number: int, button: int, v_mph: float, gas: bool) -> int:
  """The set speed after a tap. gas: the driver is on it, or was up to GAS_FRAMES ago"""
  if button > 0:
    return (number // STEP + 1) * STEP
  if gas and v_mph > number:
    return round(v_mph)
  return max((-(-number // STEP) - 1) * STEP, LOWEST)


class LowSetSpeed:
  def __init__(self):
    self.number = 0  # mph, by the rules above. The car's own while the two agree
    self.own = False  # it is the set speed, not the car's
    self.car_number = 0
    self.engaged = False
    self.button: int | None = None  # the one that is down: -1 SET, 1 RES
    self.held_frames = 0
    self.counts = False  # pressed with cruise on, so it changes the number
    self.stepped = False  # it was held long enough to go by 1
    self.quiet_frames = QUIET_FRAMES  # since the last button came up
    self.set_speed: float | None = None  # mph, the speed when cruise was switched on, if it is to be set to that
    self.set_frames = 0
    self.gas_frames = GAS_FRAMES + 1  # since the driver was on the gas

  def hold(self, button: int, car_number: int) -> None:
    moved = car_number - self.car_number
    if self.held_frames >= HOLD_MIN_FRAMES and 0 < moved * button < STEP:
      self.number = max(self.number + moved, LOWEST)
      self.stepped = True
    elif button < 0 and car_number <= FLOOR and self.held_frames >= HOLD_FRAMES:
      if (self.held_frames - HOLD_FRAMES) % HOLD_STEP_FRAMES == 0:
        self.number = max(self.number - 1, LOWEST)
      self.stepped = True

  def update_buttons(self, set_button: bool, res_button: bool, car_number: int, v_mph: float, gas: bool) -> None:
    down = {-1: set_button, 1: res_button}
    if self.button is None:
      self.button = next((button for button in down if down[button]), None)
      self.held_frames, self.stepped, self.counts = 0, False, self.engaged and self.number > 0
      if self.button is not None and not self.engaged:
        self.set_speed, self.set_frames = v_mph if self.button < 0 or car_number == 0 else None, 0
    elif down[self.button]:
      self.held_frames += 1
      if self.counts:
        self.hold(self.button, car_number)
    else:
      if self.counts and not self.stepped:
        self.number = tapped(self.number, self.button, v_mph, gas)
      self.button = None
      self.quiet_frames = 0

  def update(self, available: bool, engaged: bool, set_button: bool, res_button: bool, car_number: int, v_ego: float, gas: bool) -> int:
    """The set speed in mph, 0 for none. car_number is the car's own."""
    self.quiet_frames += 1
    self.set_frames += 1
    self.gas_frames = 0 if gas else self.gas_frames + 1
    self.update_buttons(set_button, res_button, car_number, v_ego * CV.MS_TO_MPH, self.gas_frames <= GAS_FRAMES)

    if not available or car_number == 0 < self.car_number:  # the car has forgotten its own
      self.number, self.own, self.set_speed = 0, False, None
    elif engaged and not self.engaged and self.set_speed is not None and self.set_frames <= ENGAGE_FRAMES:
      self.number = round(self.set_speed) if round(self.set_speed) >= LOWEST else FLOOR
      self.own = False
      self.set_speed = None
      self.quiet_frames = 0
    self.engaged = engaged
    self.car_number = car_number

    if 0 < self.number < FLOOR:
      self.own = True
    elif self.button is None and self.quiet_frames >= QUIET_FRAMES and (not self.own or self.number >= car_number):
      self.number, self.own = car_number, False
    return min(self.number, max(car_number, FLOOR)) if self.own else car_number
