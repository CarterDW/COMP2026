# Sky classifier talk: outline (about 10 minutes, 9 slides)

The six beats from Sky_Classifier_Final_Arc.md step 6. Figure names are the portfolio's
`sky-classifier/img/` files (sources in `results/`).

| # | Beat | Slide | Figure | The one sentence |
|---|---|---|---|---|
| 1 | A classifier must call everything something | Out of distribution | `step5_ood.png` | Shown a satellite trail, a classifier still answers with confidence; it has no "none of these" button. |
| 2 | Training on simulations, and the leaks that fake success | The ladder | `fa0_ladder_web.png` | The 93% at rung 5 was a mirage: the galaxies came from an older SDSS processing the network could tell apart on its own. |
| 3 | | One star, every rung | `fa0_strip.png` | The forward model star by star, against a real SDSS star. |
| 4 | The ledger and the necessity matrix | Removal test | `fa1_necessity.png` (and the clickable ledger on the page) | Real sky and brightness matching are essential; most of the carefully built optics are decoration for this task. |
| 5 | What the network sees | Attribution | `fa2_attribution.png` | The evidence for "star" sits on the core and the PSF wings, not the background. |
| 6 | | Feature clouds | `fa2_clouds.png` | Real sky moves simulated stars into the real cloud; after that, looking alike to the network doesn't predict accuracy. |
| 7 | The faint-galaxy failure and its fix | Redshift strip | `fa3_redshift_strip.png` | Faint real galaxies were called stars because training had none that small; artificial redshifting fixes it. |
| 8 | | The ingredient that mattered | `fa4_catcolors.png` | Real star colours took real-star accuracy from 78% to 93%, against a 98% ceiling. |
| 9 | The strangest things in the sky | Anomaly gallery | `fa5_anomalies.png` (then the live field browser) | An asteroid caught moving between exposures, which both SDSS and the network call a star. |

Caveats to have ready:
- The necessity bar (6.7 points, twice the seed scatter) was set before the removal runs.
- "Unfamiliar" thresholds flag 5% of simulated known objects (4.3–5.5% on the held-out half).
- The Mahalanobis ranking needed a "dominant detection" filter: without it, faint sources next to bright neighbours took the top slots.
