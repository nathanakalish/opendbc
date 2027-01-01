"""Keeps the car's own set speed at or above openpilot's, with taps on RES that nobody has made.

The engine computer switches cruise off when the car is driven past its number, and nothing on the bus gives it one: it only counts the SET and RES in
ES_Distance, which openpilot sends in the camera's place. 5 mph a tap, the next one 0.15 s later at best, and up to 90 mph.

So while openpilot has a set speed of its own and cruise is on, the driver's SET and RES stay out of that message. openpilot knows them from the camera's and
changes its own number with them. RES is tapped as often as the car's number needs to get there. Lowering isn't needed: the car may have any higher number.

With cruise off RES and SET switch it on. Then every press of the driver goes through as it is, and none is made up. Should one of ours arrive just as cruise
goes off, and switch it on again, it is canceled.
"""
from opendbc.car import DT_CTRL

STEP = 5  # mph
HIGHEST = 90  # mph, the most the car takes
SEND_T = 5 * DT_CTRL  # s between two ES_Distance

TAP_FRAMES = 2  # with RES, and the same without
ENGAGED_FRAMES = round(0.4 / SEND_T)  # since cruise came on: the number is there by then
QUIET_FRAMES = round(0.3 / SEND_T)  # since the brake, cancel, or a press of the driver's that the car has got
ANSWER_FRAMES = round(0.5 / SEND_T)  # after the last tap the number has followed by 0.2 s
TRIES = 3  # without any answer. Then it is left to the driver's own taps until the next ignition
UNASKED_FRAMES = round(0.5 / SEND_T)  # from a tap to cruise coming on because of it


def taps_needed(number: int, wanted: int) -> int:
  """RES goes to the next multiple of STEP"""
  wanted = min(wanted, HIGHEST)
  return max(-(-wanted // STEP) - number // STEP, 0) if number < wanted else 0


class CruiseTaps:
  def __init__(self):
    self.failed = False  # the car doesn't answer
    self.tries = 0
    self.engaged_frames = 0
    self.quiet_frames = 0
    self.since_tap = self.since_asked = UNASKED_FRAMES + 1  # frames since RES was ours, and since the driver pressed SET or RES
    self.unasked = False  # cruise is on because of us
    self.before = 0  # the car's number before these taps
    self.frames_left = 0  # of them
    self.waiting = 0  # frames for its answer

  def update(self, wanted: int, number: int, engaged: bool, moving: bool, asked: bool, stop: bool) -> dict:
    """What to change in the next ES_Distance. wanted: openpilot's set speed in mph, 0 if it goes by the car's. number: the car's. asked: the driver has SET or
    RES down. stop: cancel or the brake"""
    self.quiet_frames = 0 if stop or (asked and wanted <= 0) else self.quiet_frames + 1  # the driver's presses aren't in the message otherwise
    self.since_asked = 0 if asked else self.since_asked + 1
    self.since_tap += 1
    self.engaged_frames = self.engaged_frames + 1 if engaged else 0
    if not engaged:
      self.frames_left = self.waiting = 0
      self.unasked = False
      return {}
    if self.engaged_frames == 1 and self.since_tap <= UNASKED_FRAMES < self.since_asked:
      self.unasked = True
    if self.unasked:
      return {"Cruise_Set": 0, "Cruise_Resume": 0, "Cruise_Cancel": 1}
    if wanted <= 0 or self.failed:
      self.frames_left = self.waiting = 0
      return {}

    res = self.tap(wanted, number, moving)
    if res:
      self.since_tap = 0
    return {"Cruise_Set": 0, "Cruise_Resume": int(res)}

  def tap(self, wanted: int, number: int, moving: bool) -> bool:
    if self.quiet_frames < QUIET_FRAMES:  # cruise is about to go off, or has just come on
      self.frames_left = self.waiting = 0
      return False
    if self.waiting > 0:
      self.waiting -= 1
      if self.waiting == 0:
        self.tries = 0 if number > self.before else self.tries + 1
        self.failed = self.tries >= TRIES
      return False
    if self.frames_left == 0:
      if number <= 0 or not moving or self.engaged_frames < ENGAGED_FRAMES:
        return False
      self.before, self.frames_left = number, 2 * TAP_FRAMES * taps_needed(number, wanted)
      if self.frames_left == 0:
        return False
    self.frames_left -= 1
    if self.frames_left == 0:
      self.waiting = ANSWER_FRAMES
    return self.frames_left % (2 * TAP_FRAMES) >= TAP_FRAMES
