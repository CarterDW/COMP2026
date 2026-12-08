"""The ledger for the talk: only the six panels the talk's ledger slide mentions, three per row, big enough to read
on a projector. The full 12-panel sheet is ledger.py (the project page uses that one).

Run from anywhere:  python path/to/ledger_talk.py   -> final_arc/plots/ledger_talk.png
"""
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from nbody.plotstyle import INK, MUTED

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "plots"

# (title, what failed without it, figure): the same entries and figures as ledger.py
PANELS = [
    ("Sinks; a centrally concentrated cloud", "without them a uniform cloud splits into ~4 stars",
     "rung4_protostar_disk/plots/accretion_history.png"),
    ("Pebble accretion", "without it cores stall below 10 Mearth: no giants",
     "rung5_planet_formation/plots/formation/mass_growth.png"),
    ("Two alphas (accretion != turbulence)", "with one alpha, migration drags every giant inward",
     "rung5_planet_formation/plots/formation_pebbles_migration/accretion_final.png"),
    ("...with both: one giant survives", "2.5 MJ at 6.1 AU, migrated in from 26 AU",
     "rung5_planet_formation/plots/formation_pebbles_migration_aturb1e-4/final_system.png"),
    ("Without a planetesimal swarm", "rocky planets' orbits ~4x too excited, too many planets",
     "rung6_terrestrial/plots/terrestrial_systems.png"),
    ("With the swarm (dynamical friction)", "orbits calmer, AMD down ~4x",
     "rung6_terrestrial/plots/terrestrial_systems_pl200.png"),
]

fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
for ax, (name, note, path) in zip(axes.flat, PANELS):
    ax.imshow(Image.open(ROOT / path))
    ax.set_title(f"{name}\n{note}", color=INK, fontsize=14, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(MUTED)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "ledger_talk.png", dpi=110)
print(f"saved {OUT / 'ledger_talk.png'}")
