# Experimental Setup — Dry CNC Turning of Ti-6Al-4V

| Specification | Value |
| :--- | :--- |
| Workpiece Material | Ti-6Al-4V (Titanium Grade 5) |
| Workpiece Dimensions | Diameter $D = 30\text{ mm}$, Total Length $L_{\text{tot}} = 300\text{ mm}$ |
| Axial Cutting Length ($L_c$) | $200\text{ mm}$ per pass (dry turning) |
| CNC Machine Controller | Siemens SINUMERIK 828D |
| Cutting Tool Insert | TNMG160408 cemented carbide ($r_n = 0.8\text{ mm}$, $60^\circ$ triangular, IC $= 16\text{ mm}$) |
| Measurement Equipment | Olympus optical microscope and analysis workstation |
| Experimental Design | 20-run rotatable Central Composite Design ($\alpha = 2^{3/4} \approx 1.682$: 8 factorial, 6 axial, 6 centre points) |

## CCD Factor Levels

| Factor | $-\alpha$ (-1.682) | $-1$ | $0$ (Centre) | $+1$ | $+\alpha$ (+1.682) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cutting Speed, $V_c$ (m/min) | 82.96 | 100.00 | 125.00 | 150.00 | 167.04 |
| Spindle Speed, $N$ (rpm) | 880.18 | 1061.03 | 1326.29 | 1591.55 | 1772.40 |
| Feed Rate, $f$ (mm/rev) | 0.0659 | 0.1000 | 0.1500 | 0.2000 | 0.2341 |
| Depth of Cut, $a_p$ (mm) | 0.3296 | 0.5000 | 0.7500 | 1.0000 | 1.1704 |

## Measured Responses
- **Primary**: Flank wear ($V_B$, $\mu\text{m}$), Crater wear ($K_z$, $\mu\text{m}$), Average roughness ($R_a$, $\mu\text{m}$), Maximum roughness ($R_z$, $\mu\text{m}$).
- **Additional**: Total roughness height ($R_t$, $\mu\text{m}$), Areal average roughness ($S_a$, $\mu\text{m}$), Areal maximum height ($S_z$, $\mu\text{m}$), Pass duration ($t_c$, s).
