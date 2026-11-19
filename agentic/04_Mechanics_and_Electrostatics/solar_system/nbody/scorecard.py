"""The scorecard: the same numbers for every simulated system and for the Solar System.

Planets are surviving embryos above 0.05 Mearth inside 5 AU (as in rung6_terrestrial/analyze_terrestrial.py).
- n, the largest mass and its location
- AMD = sum m sqrt(a) (1 - sqrt(1 - e^2) cos i) / sum m sqrt(a)          (Chambers 2001)
- S_c = max over a_x of sum m / sum m [log10(a / a_x)]^2                 (Chambers 2001)
- mass inside 1.5 AU, and mass in the Mars zone 1.3-2 AU (the "small Mars" diagnostic)
- the water mass fraction of the planets: ICE_OUTSIDE times the fraction of their material that started beyond the
  snow line. This assumes ice survives every impact, so it is an upper limit.
"""
import numpy as np
from nbody.genealogy import ICE_OUTSIDE
from nbody.orbits import orbital_elements
from nbody.units import M_EARTH

M_PLANET, A_MAX = 0.05, 5.0                       # Mearth, AU

# Mercury, Venus, Earth, Mars. Earth's water: oceans 2.3e-4 of its mass; with mantle estimates up to ~1e-3.
SOLAR = dict(name="Solar System", a=np.array([0.387, 0.723, 1.0, 1.524]), e=np.array([0.206, 0.007, 0.017, 0.093]),
             inc=np.radians([7.0, 3.39, 0.0, 1.85]), m=np.array([0.055, 0.815, 1.0, 0.107]), giant_a=5.20,
             water=np.array([0.0, 0.0, 2.3e-4, 0.0]))

COLUMNS = [("n", "planets", "{:d}"), ("m_max", "largest [Me]", "{:.2f}"), ("a_largest", "at [AU]", "{:.2f}"),
           ("amd", "AMD", "{:.4f}"), ("s_c", "S_c", "{:.0f}"), ("m_in_1p5", "M<1.5AU [Me]", "{:.2f}"),
           ("m_mars_zone", "M(1.3-2AU) [Me]", "{:.2f}"), ("water", "water", "{:.1e}"), ("giant_a", "giant [AU]", "{:.2f}")]


def score(a, e, inc, m, giant_a, water):
    """Scorecard of one planetary system (masses in Mearth, water as mass fractions per planet)."""
    amd = np.sum(m * np.sqrt(a) * (1 - np.sqrt(1 - e**2) * np.cos(inc))) / np.sum(m * np.sqrt(a))
    s_c = max(m.sum() / np.sum(m * np.log10(a / ax) ** 2) for ax in np.geomspace(0.3, 5, 2000))
    return dict(n=len(m), m_max=m.max(), a_largest=a[np.argmax(m)], amd=amd, s_c=s_c, m_in_1p5=m[a < 1.5].sum(),
                m_mars_zone=m[(a > 1.3) & (a < 2.0)].sum(), water=np.sum(water * m) / m.sum(), giant_a=giant_a)


def planets(d, g):
    """The planets of a run's final state, with their water fractions from the genealogy g."""
    n_emb = int(d["n_emb"])
    x, u, m_all = d["x"][-1], d["u"][-1], d["m"][-1]
    live = np.flatnonzero(d["alive"][-1, :n_emb])
    a, e, inc = orbital_elements(x[live], u[live], d["mu"])
    m = m_all[live] / M_EARTH
    keep = (m > M_PLANET) & (a < A_MAX)
    a_giant, _, _ = orbital_elements(x[-1:], u[-1:], d["mu"])          # the giant is always last
    water = ICE_OUTSIDE * g["f_outside"][live]
    return dict(a=a[keep], e=e[keep], inc=inc[keep], m=m[keep], giant_a=a_giant[0], water=water[keep],
                index=live[keep])


def table(rows):
    """Plain-text table of (name, scorecard) rows."""
    head = f"{'system':22s}" + "".join(f"{label:>17s}" for _, label, _ in COLUMNS)
    lines = [head]
    for name, sc in rows:
        lines.append(f"{name:22s}" + "".join(f"{fmt.format(sc[key]):>17s}" for key, _, fmt in COLUMNS))
    return "\n".join(lines)
