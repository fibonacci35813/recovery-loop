"""Real glass: when does the bulb break?

The bulb is a clear LED filament bulb: 60 mm wide, E27 cap, a glass shell half a millimetre thick. It weighs 33 g.
A hit is over after half a thousandth of a second. That is too fast for the contacts of the simulation, so they only tell
how fast the glass arrives, where, and on what. From that the peak force is calculated:

    energy of the hit  =  work that bends the glass shell  +  work that dents the other side
        m v^2 / 2      =        F^2 / (2 k)                +      0.4 F^(5/3) / K^(2/3)

k: stiffness of a thin round shell under a point load (Reissner 1946).  K: contact of two round bodies (Hertz).
m: the part of the bulb's mass that has to be stopped. A bulb that is hit off its middle turns away, and less of it counts.

The glass breaks if F is larger than what this bulb can take. No two bulbs are the same, so every bulb gets its own strength.
How strong bulbs are comes from tests on real ones, with steel balls falling on them (patent application WO 84/01856):

    clear 100 W bulb, 19 mm ball: broke at 20 cm      -> 383 N
    frosted 100 W bulb, 19 mm ball: broke at 25 cm    -> 429 N
    clear bulb, 25 mm ball: broke at 35 cm            -> 785 N

So half of all bulbs break at 506 N, and two out of three lie between 340 and 750 N. Three tests are few. Treat this as a
sensible first guess, not as a measurement of your bulb. To do better: drop ten of your own bulbs and change `Bulb.median`.

Other sources: weight 30 to 36 g, from the makers' data sheets of clear 60 mm LED filament bulbs. Glass 0.4 to 0.6 mm thick,
US patent application 2002/0130600. An E27 cap has to stay on up to 3 Nm (IEC 60432-1). The grip here slips at less than 1 Nm,
so the cap is never twisted off.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import erf, log

import numpy as np

GLASS = 70e9, .22                         # stiffness (pascal) and Poisson number of soda-lime glass
OTHER = dict(wood=(1.0e9, .35), tile=(70e9, .25), steel=(200e9, .30), plastic=(3e9, .35))
GENTLE = .15                              # m/s. A slower touch never breaks the glass


@dataclass(frozen=True)
class Bulb:
    mass: float = .033                    # kilograms
    thickness: float = .0005              # metres
    median: float = 506.                  # newtons. Half of all bulbs with 0.5 mm of glass break at this force
    spread: float = .39                   # how much bulbs differ (standard deviation of the logarithm)

    def strength(self, r: np.random.Generator) -> float:
        """the force at which this one bulb breaks. The stress in the glass grows with force / thickness^2"""
        return float(self.median * (self.thickness / .0005) ** 2 * np.exp(self.spread * r.normal()))


KINDS = dict(glass=Bulb(), plastic=Bulb(median=np.inf, spread=0.))      # plastic: an LED bulb with a plastic dome. It never breaks


def shell_stiffness(thickness, radius) -> float:
    E, nu = GLASS
    return 4 * E * thickness ** 2 / (radius * np.sqrt(3 * (1 - nu ** 2)))


def contact_stiffness(material, radius, other_radius=np.inf) -> float:
    (E, nu), (E2, nu2) = GLASS, OTHER[material]
    both = 1 / ((1 - nu ** 2) / E + (1 - nu2 ** 2) / E2)
    return 4 / 3 * both * np.sqrt(1 / (1 / radius + 1 / other_radius))


def peak_force(energy, material="wood", thickness=.0005, radius=.030, other_radius=np.inf) -> float:
    """the largest force during a hit (newtons). energy in joules"""
    k, K = shell_stiffness(thickness, radius), contact_stiffness(material, radius, other_radius)
    low, high = 0., 1e5
    for _ in range(60):
        F = (low + high) / 2
        low, high = (low, F) if F * F / 2 / k + .4 * F ** (5 / 3) / K ** (2 / 3) > energy else (F, high)
    return F


@lru_cache(maxsize=None)
def _table(material, thickness, radius):
    e = np.geomspace(1e-5, 10, 120)
    return np.log(e), np.array([peak_force(x, material, thickness, radius) for x in e])


def force_of_hit(mass, speed, material, thickness, radius) -> float:
    """the same, quick: looked up in a table"""
    return float(np.interp(np.log(.5 * mass * speed ** 2 + 1e-12), *_table(material, thickness, radius)))


def chance_of(force, bulb=Bulb(), strength=1.) -> float:
    """share of all bulbs that break at this force"""
    if force <= 0 or not np.isfinite(bulb.median):
        return 0.
    return .5 * (1 + erf(log(force / (strength * bulb.median * (bulb.thickness / .0005) ** 2)) / bulb.spread / 2 ** .5))


def chance(height, material="wood", bulb=Bulb(), mass=None) -> float:
    """share of all bulbs that break when they fall on the glass from this height (metres)"""
    return chance_of(peak_force((mass or bulb.mass) * 9.81 * height, material, bulb.thickness), bulb)


if __name__ == "__main__":
    print("height (cm)        " + "".join(f"{h:6d}" for h in (5, 10, 20, 30, 50, 75, 100, 150)))
    for mat in ("wood", "tile"):
        print(f"breaks on {mat:5s} (%) " + "".join(f"{100 * chance(h / 100, mat):6.0f}" for h in (5, 10, 20, 30, 50, 75, 100, 150)))
