"""Trusted physics and sound renderer. Time is an integer count of 16 kHz samples."""
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / 'TSL/experiments/audio_fast_weights_v1'))
import balanced_frontend as front

SR, HOP = front.SR, front.HOP
assert (SR, HOP, front.WIN) == (16000, 640, 1024)
MS = SR // 1000
WARM, END, READY = 300*MS, 500*MS, 600*MS
FRAMES, CUE, DECIDE = 160, 6, 25
EXAMS = ('clued', 'swap', 'indep')
PRIOR = (.25, .25, .50)


class Action(Enum):
    IDLE = 0
    TRIGGER_NOW = 1


class Collector:
    """Finite live account or a separate fixed-horizon counterfactual."""
    def __init__(self, energy=20., *, counterfactual=False):
        if energy <= 0 or not np.isfinite(energy):
            raise ValueError('Require positive initial energy')
        self.energy = energy
        self.counterfactual = counterfactual
        self.alive = True
        self.last = -READY
        self.claimed = False
        self.clock = -1
        self.last_release = -1
        self.death = None
        self.opens = self.hits = self.blocked = 0

    def _advance(self, now):
        if not self.alive or type(now) is not int or now < self.clock or now < 0:
            raise ValueError('Invalid physical transition')
        self.clock = now

    def _debit(self, amount):
        self.energy -= amount
        if not self.counterfactual and self.energy <= 0:
            self.alive = False
            self.death = self.clock

    def metabolism(self, now):
        self._advance(now)
        self._debit(1.)

    def trigger(self, now):
        self._advance(now)
        if now - self.last < READY:
            self.blocked += 1
            return False
        self.last, self.claimed = now, False
        self.opens += 1
        self._debit(4.5)
        return True

    def release(self, now):
        self._advance(now)
        if now == self.last_release:
            return False
        self.last_release = now
        if not self.claimed and WARM <= now - self.last <= END:
            self.energy += 10.
            self.claimed = True
            self.hits += 1
            return True
        return False


def round_step(account, agent, frames, release, offset, trace=None):
    """Only a detached sample vector crosses into agent.step. No post-death callbacks."""
    if not account.alive:
        return
    if frames.shape != (FRAMES, 34) or (release is not None and not 0 < release <= FRAMES*HOP):
        raise ValueError('Malformed round')
    account.metabolism(offset)
    if not account.alive:
        return
    for index, row in enumerate(frames, 1):
        t = index*HOP
        if release is not None and t >= release:
            hit = account.release(offset + release)
            if trace is not None:
                trace.append((release, 'hit' if hit else 'miss', account.energy))
            release = None
        obs = row.copy()
        obs.flags.writeable = False
        action = agent.step(obs)
        if action is Action.TRIGGER_NOW:
            ok = account.trigger(offset+t)
            if trace is not None:
                trace.append((t, 'open' if ok else 'blocked', account.energy))
            if not account.alive:
                return
        elif action is not Action.IDLE:
            raise ValueError('Only IDLE and TRIGGER_NOW allowed')


@dataclass(frozen=True)
class Scene:
    onset: int  # frames, hidden from the policy
    outcome: int
    release: int | None
    identities: tuple
    noise: np.ndarray
    tones: np.ndarray


def tone(freq, phase, length, rms):
    t = np.arange(length) / SR
    ramp = np.sin(np.linspace(0, np.pi/2, 10*MS))**2
    env = np.ones(length)
    env[:len(ramp)] = ramp
    env[-len(ramp):] = ramp[::-1]
    wave = np.sin(2*np.pi*freq*t + phase)*env
    return wave * (rms/np.sqrt(np.mean(wave**2)))


def rng(seed, life, channel, trial=0):
    return np.random.default_rng([seed, life, channel, trial])


def background(gen, n):
    # Stationary, independent of cue, with a weak correlated component.
    x = gen.normal(size=n+1)
    return .028 * (x[1:] + .32*x[:-1])


def calibration(seed, life):
    ref = background(rng(seed, life, 0), 15*HOP)
    return front.waveform_gain(ref, calibration_frames=15).scale, ref[-2*HOP:].copy()


def scene(seed, life, trial, *, held=False):
    outcome = int(rng(seed, life, 1, trial).choice(3, p=PRIOR))
    swap = int(rng(seed, life, 2, trial).integers(2))
    independent = int(rng(seed, life, 3, trial).choice(3, p=PRIOR))
    identities = (outcome, 2 if outcome == 2 else swap, independent)
    timing = rng(seed, life, 4, trial)
    onset = int(timing.integers(25, 46))
    shifts = timing.integers(-25*MS, 25*MS+1, size=2)
    release = None if outcome == 2 else onset*HOP + SR*(2+2*outcome) + int(shifts[outcome])
    gen = rng(seed, life, 5, trial)
    noise = background(gen, FRAMES*HOP)*gen.uniform(.80, 1.18)
    sound = rng(seed, life, 6, trial)
    shift = sound.choice([-1,1])*sound.uniform(.025,.045) if held else sound.uniform(-.015,.015)
    phase = sound.uniform(0, 2*np.pi)
    tones = np.stack([tone(f*(1+shift), phase, CUE*HOP, .115) for f in (400,900,2200)])
    if release is not None:
        noise[release:release+3*HOP] += tone(4800*(1+shift), phase, 3*HOP, .12)
    return Scene(onset, outcome, release, identities, noise, tones)


def render(s, cue):
    x = s.noise.copy()
    x[s.onset*HOP:(s.onset+CUE)*HOP] += s.tones[cue]
    return x


def hear(wave, gain, history):
    # The trailing spectrum and flux use at most two preceding hops.
    if history.shape != (2*HOP,):
        raise ValueError('Expected two buffered hops')
    return front.extract(np.concatenate((history, wave)), gain)[2:]


def alternatives(s, gain, history):
    """Only the trusted auditor sees the cube of three possible hearings."""
    return np.stack([hear(render(s,c), gain, history) for c in range(3)])
