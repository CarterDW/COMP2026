# Defects talk: outline (about 10 minutes, 10 slides)

The five beats from Defects_Final_Arc.md step 11, with the figure for each slide. All paths are in
`checks/plots/`; the same figures are on the portfolio's defects pages.

| # | Beat | Slide | Figure | The one sentence |
|---|---|---|---|---|
| 1 | The universe cools and picks vacua | Kibble's argument | `kz_quench.png` (or the movie `kz_quench.mp4`) | Regions too far apart to agree pick different vacua, and where they meet there must be a defect. |
| 2 | | The knobs | the knobs table (defects landing page) | Four knobs: symmetry, cooling rate, dynamics afterwards, background. |
| 3 | How many defects form | Critical slowing down | `kz_step2_z.png` | Near T_c the system relaxes ever more slowly: τ ∝ L^z with z = 2.12 ± 0.03. |
| 4 | | The Kibble–Zurek collapse | `kz_step3_kz.png` | The frozen pattern size goes as τ_Q^0.316 ± 0.019, and snapshots at freeze-out look alike once scaled. |
| 5 | | ...but defects don't stay frozen | `kz_step5_slow.png` | Naive KZ overcounts what survives slow cooling by up to 3.6×; a two-stage model built from the steps above predicts it. |
| 6 | What happens next depends on the dynamics | The growth-law plot | `kz_step11_growth.png` | t^½ for flips, t^⅓ for swaps, (t/ln t)^½ for vortices, and η (the horizon) for relativistic defects. |
| 7 | | Flips vs swaps (movie) | `kz_step4_sidebyside.mp4` | Same start, same temperature, different laws. |
| 8 | Symmetry picks the defect | The atlas | `kz_step11_atlas.png` | Rows are the symmetry, columns the dynamics: walls or vortices, and how they grow. |
| 9 | The cosmological verdicts | Walls are fatal | `kz_step6_walls.png` (the Zel'dovich table) | Walls keep pace with the horizon until they dominate: (1 TeV)³ walls would within ~1.4 hours. |
| 10 | | Strings scale up to a log | `kz_step10_strings.png` | Global strings keep about one per horizon, climbing with the log (0.18 here vs 0.22 published): the axion question. |

Honest caveats to keep in mind for questions:
- The relativistic wall network's scaling exponent came out at 0.87–0.90, not 1 (one realization, three e-folds).
- The XY Kibble–Zurek log form fits only the slower ramps; the fastest need an extra term (as in Jelić & Cugliandolo).
- Checkerboard Metropolis has the wrong dynamics for Ising walls (t^−0.8); everything uses heat-bath (Glauber) updates.
