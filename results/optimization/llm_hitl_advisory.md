Status Assessment (Surrogate Prediction — Requires Physical Verification): At the PPO-recommended setting (Vc = 163.75 m/min, N = 1737.5 rpm, f = 0.1554 mm/rev, ap = 1.138 mm, tc = 44.5 s), predicted flank wear is VB = 78.45 um (26.1% of the 300 um ISO 3685 limit), crater wear is Kz = 196.75 um, surface roughness is Ra = 2.399 um, and Rz = 13.621 um.

Physical Drivers (Exact Coalitional SHAP): Flank wear (VB) is primarily governed by ap (mean |SHAP| = 4.514 um), crater wear (Kz) by tc (5.693 um), and surface roughness (Ra) by ap (0.268 um).

Trade-Off & Action: Relative to the CCD centre-point baseline, this surrogate setting changes MRR to 482.3 mm^3/s (+105.8%) and pass duration by -26.3% while staying within target wear (<= 100 um) and roughness (<= 2.5 um) constraints.

Constraint Warnings: None — all surrogate predictions lie within target and ISO 3685 bounds.

Operator Confirmation Required: [Accept] / [Modify] / [Reject] before any manual CNC parameter adjustment. Automated G-code generation is strictly disabled.
