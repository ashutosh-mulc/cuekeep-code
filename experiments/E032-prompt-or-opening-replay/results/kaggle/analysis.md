# E032: prompt or opening (replay)

## GLM: 29 problems from step 256, 26 from step 512

Problems that failed: 5. Agreement with the trace 0.9991. Round-off floor over the schedule 0.001 [0.001, 0.001].
Checks: 5 of 40 problems failed, more than 10 %

| ratio of summed KL | value [95 % CI] |
|---|---|
| schedule / FastV, from 256 | 0.394 [0.315, 0.467] |
| prompt whole / FastV, from 256 | 0.615 [0.555, 0.683] |
| opening whole / FastV, from 256 | 0.863 [0.739, 1.008] |
| **R1** opening minus prompt, from 256 | -0.248 [-0.408, -0.098] |
| the same, from 512 (reported only) | -0.239 [-0.367, -0.141] |
| opening / prompt whole only, from 512 | 0.706 [0.607, 0.795] |
| later window / prompt whole only, from 512 | 0.855 [0.811, 0.900] |
| **R2** opening minus later window | 0.149 [0.047, 0.266] |
| **R3** random third / FastV's third | 0.992 [0.805, 1.234] |
| **R4** no image / FastV's third | 2.631 [2.106, 3.359] |

Mean KL from step 256: null 0.00001, pp 0.03015, wp 0.01854, po 0.02602, ww 0.01188, late 0.01119, rand0 0.01197, rand1 0.01160, none 0.03125, rand 0.01178

Readings: R1 `not_used`, R2 `not_used`, R3 `not_used`

## Qwen: 70 problems from step 256, 66 from step 512

Problems that failed: 8. Agreement with the trace 0.9995. Round-off floor over the schedule 0.001 [0.001, 0.001].
Checks: all passed

| ratio of summed KL | value [95 % CI] |
|---|---|
| schedule / FastV, from 256 | 0.485 [0.412, 0.555] |
| prompt whole / FastV, from 256 | 0.713 [0.648, 0.779] |
| opening whole / FastV, from 256 | 0.860 [0.796, 0.926] |
| **R1** opening minus prompt, from 256 | -0.147 [-0.237, -0.055] |
| the same, from 512 (reported only) | -0.187 [-0.300, -0.045] |
| opening / prompt whole only, from 512 | 0.723 [0.626, 0.801] |
| later window / prompt whole only, from 512 | 0.848 [0.798, 0.881] |
| **R2** opening minus later window | 0.125 [0.058, 0.205] |
| **R3** random third / FastV's third | 1.065 [0.915, 1.281] |
| **R4** no image / FastV's third | 3.259 [2.677, 4.072] |

Mean KL from step 256: null 0.00001, pp 0.01567, wp 0.01117, po 0.01348, ww 0.00759, late 0.00682, rand0 0.00845, rand1 0.00772, none 0.02474, rand 0.00808

Readings: R1 `prompt`, R2 `opening_special`, R3 `unclear`

General (both models give it): R1 no, R2 no, R3 no
