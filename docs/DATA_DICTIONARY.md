# Data Dictionary

**Authoritative Source File**: `data/raw/SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx` (Worksheet: `Sheet1`)  
**SHA-256 Checksum**: `c8ccc240e665ae0b9b83696d374c54dd919b0a9737ab52cc365cc315929e35f8`  
**Dimensions**: 20 experimental runs × 16 raw columns (0 missing values, 0 duplicate `RunOrder` or `StdOrder`).

## 1. Raw Experimental Columns (`Sheet1`)

| Raw Column | Standardized Name | Role | Units | Range (20 Runs) | Description |
|---|---|---|---|---|---|
| `StdOrder` | `StdOrder` | DoE Metadata | — | 1 – 20 | Standard rotatable CCD order |
| `RunOrder` | `RunOrder` | DoE Metadata | — | 1 – 20 | Randomized execution order on CNC lathe |
| `PtType` | `PtType` | DoE Metadata | — | `{-1, 0, 1}` | CCD point type: 8 factorial (`1`), 6 axial (`-1`), 6 centre (`0`) |
| `Blocks` | `Blocks` | DoE Metadata | — | `1` | Single experimental block |
| `Speed (m/min)` | `Vc` | Process Input | m/min | 82.96 – 167.04 | Cutting speed ($V_c$) |
| `Feed (mm/rev)` | `f` | Process Input | mm/rev | 0.0659 – 0.2341 | Feed rate ($f$) |
| `DoC (mm)` | `ap` | Process Input | mm | 0.3296 – 1.1704 | Depth of cut ($a_p$) |
| `Length of Cut (mm)` | `L` | Process Constant | mm | 200.0 | Axial cutting length per pass ($L_c$) |
| `Time Taken (hh:mm:ss)` | `Time_s` | Process Input | s | 35.0 – 137.0 | Recorded cutting pass duration ($t_c$) |
| `Flank Wear (um)` | `VB` | Primary Response | µm | 41.32 – 170.03 | Maximum flank wear land width ($V_B$) |
| `Crater Wear (um)` | `Kz` | Primary Response | µm | 132.42 – 231.02 | Crater wear depth ($K_z$) |
| `Ra (um)` | `Ra` | Primary Response | µm | 0.650 – 5.290 | Arithmetic mean profile roughness ($R_a$) |
| `Rz (um)` | `Rz` | Primary Response | µm | 3.740 – 31.110 | Ten-point maximum profile height ($R_z$) |
| `Rt (um)` | `Rt` | Additional Response | µm | 4.890 – 36.200 | Total profile height ($R_t$) |
| `Sa (um)` | `Sa` | Additional Response | µm | 0.640 – 9.350 | Areal arithmetic mean roughness ($S_a$) |
| `Sz (um)` | `Sz` | Additional Response | µm | 4.860 – 45.740 | Areal maximum height roughness ($S_z$) |

## 2. Derived Force-Free Physics Features (`data/processed/physics_features_dataset.csv`)

| Column | Formula | Units | Physical Meaning |
|---|---|---|---|
| `N_rpm` | $1000 V_c / (\pi D)$ ($D = 30$ mm) | rev/min | Spindle rotational speed |
| `tc_kinematic_s` | $60 L_c / (N f)$ ($L_c = 200$ mm) | s | Kinematic pass duration |
| `MRR` | $(1000/60) V_c f a_p$ | $\text{mm}^3/\text{s}$ | Volumetric material removal rate |
| `Ra_th_um` | $(f^2 / (8 r_n)) \times 10^3$ ($r_n = 0.8$ mm) | µm | Ideal kinematic surface roughness |
| `A_chip_mm2` | $f \cdot a_p$ | $\text{mm}^2$ | Uncut chip cross-sectional area |
| `I_Vf_m_mm_min` | $V_c \cdot f$ | $\text{m}\cdot\text{mm}/(\text{min}\cdot\text{rev})$ | Speed-feed thermal-friction interaction |
| `MRR_idx` | $V_c \cdot f \cdot a_p$ | $\text{m}\cdot\text{mm}^2/(\text{min}\cdot\text{rev})$ | Unscaled material removal index |

## 3. Sensor & Measurement Boundary

All responses were measured offline using an Olympus optical microscope after dry turning on a Siemens SINUMERIK 828D lathe with TNMG160408 cemented carbide inserts. No dynamometer, cutting-force, temperature, vibration, or acoustic-emission measurements exist in this dataset.
