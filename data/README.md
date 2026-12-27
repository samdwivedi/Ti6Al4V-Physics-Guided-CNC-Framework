# Dataset Documentation

## Authoritative Raw Workbook

- **File**: `data/raw/SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx` (also mirrored at `data/raw/original_dataset.xlsx`)
- **Worksheet**: `Sheet1` (20 rows x 16 columns, 0 missing values)
- **SHA-256**: `c8ccc240e665ae0b9b83696d374c54dd919b0a9737ab52cc365cc315929e35f8`

## Experimental Context

- **Material**: Ti-6Al-4V (Grade 5 Titanium Alloy), 30 mm diameter, 300 mm total length, 200 mm cutting length
- **Process**: Dry CNC turning on a Siemens SINUMERIK 828D controller
- **Cutting Tool**: TNMG160408 cemented carbide insert (nose radius $r_n = 0.8$ mm)
- **Design of Experiments**: 20-run rotatable Central Composite Design (8 factorial, 6 axial at $\alpha \approx 1.682$, 6 centre-point replicates)
- **Metrology**: Olympus optical microscope for flank wear ($V_B$), crater wear ($K_z$), and surface roughness ($R_a, R_z, R_t, S_a, S_z$)
- **Sensor Scope**: No dynamometer, cutting-force, temperature, vibration, or acoustic-emission sensors were deployed.

## Processed Files (`data/processed/`)

| File | Description |
|---|---|
| `primary_measured_dataset.csv` | Standardized 20-run experimental table with numeric cutting time (`Time_s`) and kinematic descriptors (`N_rpm`, `tc_kinematic_s`, `MRR`) |
| `physics_features_dataset.csv` | 20-run dataset augmented with the 8 force-free physics-guided features (`Vc`, `f`, `ap`, `tc`, `Ra_th`, `A_chip`, `I_Vf`, `MRR_idx`) |
| `dataset_audit.json` | Automated integrity, SHA-256, CCD composition, centre-point repeatability, and descriptive statistics report |
