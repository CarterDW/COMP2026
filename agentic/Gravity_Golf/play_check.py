"""Check the browser physics (portfolio gravity-golf/play/physics.js) against the Python reference shots.

    python play_check.py [PORTFOLIO_DIR]

Runs every shot in results/play/validate.json (the AI and optimizer shots on all 40 holes plus 6 random shots
each) through physics.js in headless Chromium, starting from the stored launch velocity, and compares the
outcome, event time, closest approach to the hole, closest approach to each body and end point with play_export's
float64 fly(). Same operations in the same order, so they should agree to the bit; the check allows 1e-12.
Also replays the AI and optimizer shots from (theta, v) with the browser's own cos/sin, and reports how many
outcomes change (they may, on long chaotic flights; the page always replays stored shots from vx, vy).
Needs Playwright's Chromium; the missing system libraries come from the conda env "browserlibs".
"""
import json, os, sys
from playwright.sync_api import sync_playwright

PORT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/sites/comp2026-portfolio")
JS = open(os.path.join(PORT, "gravity-golf/play/physics.js")).read()
game = json.load(open("results/play/courses.json"))
val = json.load(open("results/play/validate.json"))
env = dict(os.environ, LD_LIBRARY_PATH=os.path.expanduser("~/anaconda3/envs/browserlibs/lib"))
NAMES = ["timeout", "sunk", "crash", "out"]

with sync_playwright() as p:
    b = p.chromium.launch(env=env)
    pg = b.new_page()
    pg.add_script_tag(content=JS)
    res = pg.evaluate("""([game, val]) => val.map(v => v.shots.map(s => {
        const f = GG.fly(game, game.holes[v.hole], 0, 0, {vx: s.vx, vy: s.vy});
        const g = GG.fly(game, game.holes[v.hole], s.theta, s.v);
        return {outcome: f.outcome, t: f.t, dmin: f.dmin, rmin: f.rmin, end: [f.x, f.y], outcome_trig: g.outcome};
    }))""", [game, val])
    b.close()

n = worst = mism = trig = 0
for v, rs in zip(val, res):
    for k, (s, r) in enumerate(zip(v["shots"], rs)):
        n += 1
        mism += s["outcome"] != r["outcome"]
        d = max([abs(s["t"] - r["t"]), abs(s["dmin"] - r["dmin"]), abs(s["end"][0] - r["end"][0]),
                 abs(s["end"][1] - r["end"][1])] + [abs(a - c) for a, c in zip(s["rmin"], r["rmin"])])
        worst = max(worst, d)
        if k < 2:
            trig += s["outcome"] != r["outcome_trig"]
ok = mism == 0 and worst <= 1e-12
print(f"[{'PASS' if ok else 'FAIL'}] {n} shots: outcome mismatches {mism}, largest difference {worst:.1e} "
      f"(t, d_min, r_min, end point)")
print(f"info: replaying the {2 * len(val)} AI/optimizer shots from (theta, v) with the browser's cos/sin changes "
      f"{trig} outcomes")
sys.exit(0 if ok else 1)
