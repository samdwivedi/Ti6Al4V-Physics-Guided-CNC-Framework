# Methodology — A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V

## 1. End-to-End Pipeline
1. **Experimental Acquisition & Audit**: 20-run rotatable Central Composite Design (CCD) on Ti-6Al-4V Grade 5 (`Original_Data_Unchanged` sheet). All 20 observations, including unusual surface-roughness Runs 7 and 8, are preserved verbatim for primary modeling.
2. **Force-Free Physics Feature Engineering**: Four physical descriptors are derived strictly from controllable machining parameters and insert geometry ($r_n = 0.8\text{ mm}$, $D = 30\text{ mm}$, $L_c = 200\text{ mm}$):
   - $N = \frac{1000 V_c}{\pi D}$ (rpm)
   - $t_c = \frac{60 L_c}{N f}$ (s)
   - $\text{MRR} = \frac{1000}{60} V_c f a_p$ ($\text{mm}^3/\text{s}$)
   - $R_{a,\text{th}} = \frac{f^2}{8 r_n} \times 10^3$ ($\mu\text{m}$), $A_{\text{chip}} = f \cdot a_p$, $I_{Vf} = V_c \cdot f$, $\text{MRR}_{\text{idx}} = V_c \cdot f \cdot a_p$
3. **Strict Leave-One-Out Cross-Validation (LOOCV)**: In each of the 20 folds, all scalers, power-law backbones, and model parameters are fitted exclusively on the 19 training observations and evaluated on the single held-out run.
4. **Exact Coalitional SHAP**: Analytical evaluation over all $2^4 = 16$ coalitions of $F = \{V_c, f, a_p, t_c\}$ for `VB`, `Kz`, `Ra`, and `Rz`, guaranteeing exact additivity ($\phi_0 + \sum_j \phi_j = \hat{y}$, verified error $< 2 \times 10^{-13}$).
5. **PPO Adaptive Optimization**: Continuous-action clipped-ratio PPO trained over the PINN surrogate within validated CCD bounds to balance MRR against predicted flank wear ($\hat{V}_B \le 100\,\mu\text{m}$) and surface roughness ($\hat{R}_a \le 2.5\,\mu\text{m}$). Note: implemented as a stateless 1-step clipped Gaussian policy over the PINN surrogate with batch-standardized advantages (matching Report Table 8 and Figure 12 verbatim).
6. **Human-in-the-Loop (HITL) Advisory**: Structured JSON payload passed to `Qwen2.5-7B-Instruct` (or deterministic offline fallback) with low-temperature decoding (`temperature=0.2, top_p=0.90, max_tokens=300`), explicit operator approval (`[Accept] / [Modify] / [Reject]`), and zero automated G-code generation.
7. **Separate $S_a$ Sensitivity Analysis**: Isolated what-if comparison between original measured $S_a$ and quadratic-RSM trend-estimated $S_a$ for Runs 7 and 8 (`20.101 -> 1.011 um`, `3.750 -> 1.023 um`).
