# Exact Coalitional SHAP Explainability Audit

**Module**: `src/explainability.py`  
**Method**: Exact coalitional Shapley values over all $2^4 = 16$ feature subsets of $\mathcal{F} = \{V_c, f, a_p, t_c\}$ (Report Section 4.4, Eq. 24).

## 1. Algorithmic Verification & Vectorization

Because $|\mathcal{F}| = 4$, Monte Carlo sampling approximation is unnecessary. In `src/explainability.py`, `exact_shap_values()` precomputes the marginal expectation $\mathbb{E}[f(X) \mid X_S = x_{i,S}]$ across all $n \times n = 400$ background-intervened rows in a single batched `model.predict()` call per coalition bitmask ($16$ calls total per target instead of $1,280$).

- **Runtime (all 4 targets)**: `0.01 s`
- **Additivity Check ($\max_i | \phi_0 + \sum_{j=1}^4 \phi_{i,j} - \hat{y}_i |$ )**: **`1.71e-13`** (machine precision)
- **Determinism**: Bitwise identical across repeated executions (verified in `tests/test_shap_ppo_hitl.py`).

## 2. Verified Global Attribution Table (Mean $|\phi_j|$, µm)

| Feature | $V_B$ Mean $|\phi|$ | $V_B$ Share | $K_z$ Mean $|\phi|$ | $K_z$ Share | $R_a$ Mean $|\phi|$ | $R_a$ Share | $R_z$ Mean $|\phi|$ | $R_z$ Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **$V_c$** | 0.3278 | 4.8% | 0.1124 | 1.0% | 0.0161 | 2.3% | 0.1019 | 2.5% |
| **$f$** | 0.4252 | 6.2% | 2.3033 | 19.7% | 0.2134 | 30.1% | 1.2508 | 30.3% |
| **$a_p$** | **4.5143** | **65.8%** | 3.5761 | 30.6% | **0.2684** | **37.9%** | **1.5805** | **38.3%** |
| **$t_c$** | 1.5905 | 23.2% | **5.6932** | **48.7%** | 0.2105 | 29.7% | 1.1892 | 28.8% |

## 3. Physical & Metallurgical Consistency

- **Flank Wear ($V_B$)**: Dominated by depth of cut $a_p$ (65.8%), matching increased cutting-edge engagement and abrasive flank contact load in Ti-6Al-4V dry turning.
- **Crater Wear ($K_z$)**: Dominated by cutting duration $t_c$ (48.7%) and $a_p$ (30.6%), consistent with thermally activated tool-chip diffusion wear over sustained dry cutting.
- **Surface Roughness ($R_a, R_z$)**: Co-governed by $a_p$ (~38%), feed rate $f$ (~30%), and cutting duration $t_c$ (~29%), reflecting the interaction of kinematic feed marks ($R_{a,\text{th}} = f^2 / 8 r_n$) with tool-edge wear and built-up-edge dynamics.
