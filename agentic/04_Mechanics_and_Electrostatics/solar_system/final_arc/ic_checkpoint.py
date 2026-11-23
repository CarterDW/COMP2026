"""Write a t = 0 checkpoint of a Rung 6c run (same initial conditions as run_rung6c.py, bit for bit) so energy_trace.py
can follow the first few hundred kyr. Read-only on run data; writes data/check/ic_<TAG>_checkpoint.npz.

    python ic_checkpoint.py <run_rung6c.py options>     e.g. --seed 3 --inner-mass 1.87 --fragment --nested
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE / "run_rung6c.py").read_text()
setup = src[:src.index("\ndef regimes")]                 # everything before the main loop: ICs, rc, log
assert "--resume" not in sys.argv
sys.argv[0] = str(HERE / "run_rung6c.py")
g = {"__file__": str(HERE / "run_rung6c.py"), "__name__": "ic"}
exec(compile(setup, "run_rung6c.py", "exec"), g)
np = g["np"]
out = HERE / "data" / "check" / f"ic_{g['TAG']}_checkpoint.npz"
np.savez(out, Q=g["Q"], v=g["v"], m=g["m"], R=g["R"], alive=g["alive"], comp=g["comp"], rc=g["rc"], t=0.0, n_log=0,
         log=g["log"][:0])
print(f"wrote {out}; n = {len(g['m'])}, n_emb = {g['n_emb']}, N_PL = {g['N_PL']}, N_SPARE = {g['N_SPARE']}, "
      f"M_FRAG = {g['M_FRAG'] / g['M_EARTH']:.5f} Mearth")
