"""Final arc, step 0: the physics ledger, one panel per ingredient, assembled from the rungs' existing figures.

Run from anywhere:  python path/to/ledger.py   -> final_arc/plots/ledger.png

Each panel is the figure that showed the failure without the ingredient (or its fix). The website uses the full-size
originals; this sheet is the overview. Paths are relative to solar_system/.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from nbody.plotstyle import INK, MUTED

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "plots"

# (rung, ingredient, what failed without it, figure)
LEDGER = [
    ("1", "Symplectic integrator", "Euler's energy drifts; orbits spiral out",
     "rung1_gravity_leapfrog/plots/leapfrog_vs_euler.png"),
    ("2", "Gravitational softening", "energy error stops falling with dt: close pairs",
     "rung2_cold_collapse/plots/softening_energy.png"),
    ("2-3", "Gas pressure + dissipation (SPH)", "a cold cloud bounces and ejects ~20% of its mass",
     "rung2_cold_collapse/plots/keeping_the_cloud_bound.png"),
    ("4", "Sinks; jittered, centrally concentrated cloud", "a uniform cloud splits into ~4 stars",
     "rung4_protostar_disk/plots/accretion_history.png"),
    ("4b", "One-zone protostar", "no star: no luminosity, no ignition",
     "rung4b_ignition/plots/hr_track.png"),
    ("5", "Pebble accretion", "cores stall below 10 Mearth: no giants",
     "rung5_planet_formation/plots/formation/mass_growth.png"),
    ("5", "Two-alpha disk (alpha_acc != alpha_turb)", "migration drags every giant inward",
     "rung5_planet_formation/plots/formation_pebbles_migration/accretion_final.png"),
    ("5", "...with both: one giant survives", "2.5 MJ at 6.1 AU, migrated in from 26 AU",
     "rung5_planet_formation/plots/formation_pebbles_migration_aturb1e-4/final_system.png"),
    ("6", "Without a planetesimal swarm", "orbits ~4x too excited (AMD), too many planets",
     "rung6_terrestrial/plots/terrestrial_systems.png"),
    ("6", "Planetesimal swarm (dynamical friction)", "with it: AMD down ~4x, fewer planets",
     "rung6_terrestrial/plots/terrestrial_systems_pl200.png"),
    ("6b", "Pebble drift + streaming instability", "not enough: no planetesimals inside 2.7 AU",
     "rung6b_inner_disk/plots/inner_disk.png"),
    ("6", "Genealogy (final arc, step 0)", "big planets are scattered-in water worlds",
     "rung6_terrestrial/plots/genealogy_seed7_pl200.png"),
]

cols = 4
rows = -(-len(LEDGER) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows))
for ax, (rung, name, failure, path) in zip(axes.flat, LEDGER):
    img = Image.open(ROOT / path)
    ax.imshow(img)
    ax.set_title(f"Rung {rung}: {name}\n{failure}", color=INK, fontsize=10, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(MUTED)
for ax in axes.flat[len(LEDGER):]:
    ax.set_visible(False)
fig.suptitle("The physics ledger: every ingredient was added because the simpler model failed in a specific way",
             color=INK, fontsize=14)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "ledger.png", dpi=130)
print(f"saved {OUT / 'ledger.png'}")
