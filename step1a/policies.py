"""Handwritten audio baselines. Counters and all other memory are policy-owned."""
import numpy as np
from world import Action

NAMES = ('never', 'both', 'blind_early', 'blind_late', 'absence', 'reflex',
         'specialist', 'one_bit', 'noisy', 'full', 'periodic', 'spam')


def token(x):
    # Fixed acoustic template. No trial-aligned frame access.
    if x[32] < -1.80:
        return -1
    band = int(np.argmax(x[:32]))
    if 9 <= band <= 11:
        return 0
    if 13 <= band <= 16:
        return 1
    if 19 <= band <= 23:
        return 2
    if 26 <= band <= 30:
        return 3
    return -1


class Listener:
    def __init__(self, name, seed=0):
        if name not in NAMES:
            raise ValueError(name)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.clear()

    def clear(self):
        self.age = 1000
        self.memory = -1
        self.released = False
        self.pulse_age = 1000
        self.count = 0

    def step(self, x):
        name = self.name
        self.count += 1
        if name == 'never':
            return Action.IDLE
        if name == 'periodic':
            return Action.TRIGGER_NOW if self.count % 25 == 0 else Action.IDLE
        if name == 'spam':
            return Action.TRIGGER_NOW
        self.age += 1
        self.pulse_age += 1
        heard = token(x)
        if heard == 3 and self.pulse_age > 10:
            self.pulse_age = 0
            self.released = True
            if name == 'reflex':
                return Action.TRIGGER_NOW
        if 0 <= heard <= 2 and self.age > 110:
            self.age = 0
            self.released = False
            if name == 'one_bit':
                self.memory = int(heard != 2)
            elif name == 'specialist':
                self.memory = int(heard == 0)
            elif name in ('noisy','full'):
                if name == 'noisy' and self.rng.random() < .2:
                    heard = (heard + int(self.rng.integers(1,3))) % 3
                self.memory = heard
        # The agent counts its own 40 ms ticks since the first audible cue frame.
        if self.age == 39:
            fire = (name in ('both','blind_early')
                    or (name in ('specialist','one_bit') and self.memory == 1)
                    or (name in ('full','noisy') and self.memory == 0))
        elif self.age == 89:
            fire = (name in ('both','blind_late')
                    or (name == 'absence' and not self.released)
                    or (name == 'one_bit' and self.memory == 1 and not self.released)
                    or (name in ('full','noisy') and self.memory == 1))
        else:
            fire = False
        return Action.TRIGGER_NOW if fire else Action.IDLE


class DelayedReader:
    """Read once on request. No actions are available during observation."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.h = np.zeros(3)
        self.delta = np.zeros(3)
        self.count = 0

    def observe(self, x):
        sound = token(x)
        if 0 <= sound < 3:
            self.h[sound] += 1
            self.delta[sound] += .01
            self.count += 1

    def choose(self):
        # Ties default to a fixed class. The paired audit balances all classes.
        scores = self.h + self.delta
        return int(scores.argmax()), int(scores[:2].argmax())
