# Qwen2.5-7B-Instruct Advisory Layer & Human-in-the-Loop (HITL) Governance

**Module**: `src/llm_advisory.py`  
**Reference**: Approved End-Review Report Section 4.6

## 1. Architecture & Decoding Configuration

- **Target Model**: `Qwen2.5-7B-Instruct` via any OpenAI-compatible local/private inference endpoint (`QWEN_API_BASE_URL`, optional `QWEN_API_KEY`).
- **Decoding Parameters**: `temperature = 0.2`, `top_p = 0.90`, `max_tokens = 300`.
- **Structured Input Contract**: `build_advisory_payload()` serializes PINN surrogate predictions, CCD centre baseline comparisons, exact SHAP dominant drivers for `VB`, `Kz`, `Ra`, `Rz`, constraint status, and safety governance flags into a strict JSON payload.

## 2. Explicit Live vs. Offline Fallback Distinction

When `QWEN_API_BASE_URL` is not configured (e.g., offline CI or CPU-only workstations), `query_qwen_advisory()` invokes `generate_deterministic_advisory()` and explicitly tags the JSON and Markdown outputs:

```json
{
  "model": "Qwen2.5-7B-Instruct (deterministic-offline-fallback)",
  "inference_mode": "deterministic_offline_fallback",
  "live_llm_invoked": false,
  "human_approval_required": true,
  "operator_decision": "PENDING_HUMAN_REVIEW",
  "cnc_gcode_generated": false
}
```

This guarantees complete honesty: offline template outputs are never misrepresented as live GPU LLM inference.

## 3. Non-Negotiable Safety Invariants

1. **Zero Automated G-Code Generation**: `cnc_gcode_generation_permitted: false` in the system prompt and payload; live responses are scanned and rejected if any G/M-code token (`G00 `, `G01 `, `G96 `, `M03 `) appears.
2. **Mandatory Human Gate**: Every operator brief terminates with `[Accept] / [Modify] / [Reject]` requiring explicit machinist approval before manual parameter entry on the Siemens SINUMERIK 828D controller.
3. **Constraint Alert Escalation**: Violations of target bounds ($V_B > 100\,\mu\text{m}$ or $R_a > 2.5\,\mu\text{m}$) or ISO 3685 tool-life threshold ($V_B > 300\,\mu\text{m}$) trigger structured warning banners (verified in `tests/test_shap_ppo_hitl.py`).
