# Overnight 2026-11-25 (unattended queue, overnight_queue.sh)

Stopped at 07:33. Everything is paused losslessly, so the laptop can be closed.
Resume the solar runs later with: `04_Mechanics_and_Electrostatics/solar_system/final_arc/resume_all_rung6c.sh`

## Solar runs (Rung 6c, of 20 Myr)

| run | start Myr | end Myr |
|---|---|---|
| rung6c_seed1_inner1.87_frag_nested | 7.28 | 8.77 |
| rung6c_seed1_pl200_inner1.87 | 6.47 | 7.35 |
| rung6c_seed1_pl200_inner1.87_frag | 7.94 | 8.94 |
| rung6c_seed1_pl200_inner1.87_frag_ecc0.333_nested | 1.22 | 1.57 |
| rung6c_seed1_pl200_inner1.87_frag_ecc3_nested | 2.28 | 2.29 |
| rung6c_seed1_pl200_inner1.87_frag_nogiant | 5.13 | 5.79 |
| rung6c_seed2_inner1.87_frag_nested | 9.39 | 12.54 |
| rung6c_seed2_pl200_inner1.87 | 5.83 | 6.64 |
| rung6c_seed2_pl200_inner1.87_frag | 6.71 | 7.66 |
| rung6c_seed2_pl200_inner1.87_frag_ecc0.333_nested | 1.26 | 1.63 |
| rung6c_seed2_pl200_inner1.87_frag_ecc3_nested | 2.06 | 2.07 |
| rung6c_seed2_pl200_inner1.87_frag_nogiant | 5.08 | 5.74 |
| rung6c_seed3_inner1.87_frag_nested | 9.13 | 11.20 |
| rung6c_seed3_pl200_inner1.87 | 8.19 | 9.31 |
| rung6c_seed3_pl200_inner1.87_frag | 6.00 | 6.76 |
| rung6c_seed3_pl200_inner1.87_frag_ecc0.333_nested | 1.41 | 1.79 |
| rung6c_seed3_pl200_inner1.87_frag_ecc3_nested | 2.28 | 2.29 |
| rung6c_seed3_pl200_inner1.87_frag_nogiant | 5.11 | 5.75 |
| rung6c_seed4_inner1.87_frag_nested | 8.52 | 10.88 |
| rung6c_seed4_pl200_inner1.87 | 8.07 | 9.29 |
| rung6c_seed4_pl200_inner1.87_frag | 6.41 | 7.30 |
| rung6c_seed4_pl200_inner1.87_frag_ecc0.333_nested | 1.22 | 1.57 |
| rung6c_seed4_pl200_inner1.87_frag_ecc3_nested | 2.34 | 2.35 |
| rung6c_seed4_pl200_inner1.87_frag_nogiant | 4.74 | 5.29 |
| rung6c_seed5_pl200_inner1.87 | 6.24 | 7.04 |
| rung6c_seed5_pl200_inner1.87_frag | 5.97 | 6.74 |
| rung6c_seed6_pl200_inner1.87 | 6.60 | 7.68 |
| rung6c_seed6_pl200_inner1.87_frag | 6.68 | 7.56 |
| rung6c_seed7_pl200_inner1.87 | 7.80 | 8.89 |
| rung6c_seed7_pl200_inner1.87_frag | 5.40 | 6.02 |
| rung6c_seed8_pl200_inner1.87 | 6.72 | 7.72 |
| rung6c_seed8_pl200_inner1.87_frag | 6.35 | 7.14 |

## Gravity golf step 3

- floor_s1: stopped after update 899; resume with: python step3.py --run floor_s1 --bonus 1 --resume
- floor_s2: stopped after update 887; resume with: python step3.py --run floor_s2 --resume
- wide_s1: 
- wide_s2: 

## Queue log

```
02:57:21 queue start; hard stop at Wed 07:30
started seed 1 (pid 1347648), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_pl200_inner1.87.log
started seed 2 (pid 1347650), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_pl200_inner1.87.log
started seed 3 (pid 1347652), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_pl200_inner1.87.log
started seed 4 (pid 1347654), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_pl200_inner1.87.log
started seed 5 (pid 1347656), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed5_pl200_inner1.87.log
started seed 6 (pid 1347658), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed6_pl200_inner1.87.log
started seed 7 (pid 1347660), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed7_pl200_inner1.87.log
started seed 8 (pid 1347662), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed8_pl200_inner1.87.log
started seed 1 (pid 1347667), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_pl200_inner1.87_frag.log
started seed 2 (pid 1347669), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_pl200_inner1.87_frag.log
started seed 3 (pid 1347671), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_pl200_inner1.87_frag.log
started seed 4 (pid 1347673), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_pl200_inner1.87_frag.log
started seed 5 (pid 1347675), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed5_pl200_inner1.87_frag.log
started seed 6 (pid 1347677), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed6_pl200_inner1.87_frag.log
started seed 7 (pid 1347679), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed7_pl200_inner1.87_frag.log
started seed 8 (pid 1347681), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed8_pl200_inner1.87_frag.log
started seed 1 (pid 1347686), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_pl200_inner1.87_frag_nogiant.log
started seed 2 (pid 1347688), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_pl200_inner1.87_frag_nogiant.log
started seed 3 (pid 1347690), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_pl200_inner1.87_frag_nogiant.log
started seed 4 (pid 1347692), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_pl200_inner1.87_frag_nogiant.log
started seed 1 (pid 1347697), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_inner1.87_frag_nested.log
started seed 2 (pid 1347699), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_inner1.87_frag_nested.log
started seed 3 (pid 1347701), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_inner1.87_frag_nested.log
started seed 4 (pid 1347703), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_inner1.87_frag_nested.log
started seed 1 (pid 1347708), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_pl200_inner1.87_frag_ecc3_nested.log
started seed 2 (pid 1347710), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_pl200_inner1.87_frag_ecc3_nested.log
started seed 3 (pid 1347712), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_pl200_inner1.87_frag_ecc3_nested.log
started seed 4 (pid 1347714), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_pl200_inner1.87_frag_ecc3_nested.log
started seed 1 (pid 1347719), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed1_pl200_inner1.87_frag_ecc0.333_nested.log
started seed 2 (pid 1347721), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed2_pl200_inner1.87_frag_ecc0.333_nested.log
started seed 3 (pid 1347723), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed3_pl200_inner1.87_frag_ecc0.333_nested.log
started seed 4 (pid 1347725), log: /home/carterw/COMP2026/agentic/04_Mechanics_and_Electrostatics/solar_system/final_arc/data/rung6c_seed4_pl200_inner1.87_frag_ecc0.333_nested.log
02:59:21 solar: 32 run_rung6c processes running (expect 32)
02:59:22 solar runs reniced to +10
02:59:22 golf: started floor_s1 (--bonus 1 --resume)
02:59:42 golf: started floor_s2 (--bonus 1 --resume)
03:27:56 queue start; hard stop at Wed 07:30 (SKIP_SOLAR=1)
03:36:57 golf: floor_s1 ended: stopped after update 899; resume with: python step3.py --run floor_s1 --bonus 1 --resume
03:36:57 golf: started floor_s2 (--bonus 1 --resume)
03:48:27 golf: floor_s2 ended: stopped after update 887; resume with: python step3.py --run floor_s2 --resume
03:48:27 golf: started wide_s1 (--bonus 1 --lr 1e-4 --width 512 --depth 3 --seed 1)
04:11:57 golf: wide_s1 ended: 
04:11:57 golf: started wide_s2 (--bonus 1 --lr 1e-4 --width 512 --depth 3 --seed 2)
04:33:27 golf: wide_s2 ended: 
04:33:27 golf: regenerating step 3 figures
04:33:32 golf: figures exit code 0
05:03:33 progress: 28 solar runs; Myr range 1.30-10.50
05:33:33 progress: 28 solar runs; Myr range 1.30-10.90
06:03:33 progress: 28 solar runs; Myr range 1.40-11.30
06:33:34 progress: 28 solar runs; Myr range 1.40-11.70
07:03:34 progress: 28 solar runs; Myr range 1.50-12.10
07:30:34 stopping (deadline or kill switch)
stop requested; waiting for the runs to checkpoint...
all runs stopped and checkpointed
07:33:54 all jobs stopped; writing report
```
