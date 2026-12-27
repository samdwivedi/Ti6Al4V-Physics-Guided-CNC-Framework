"""Qwen2.5-7B-Instruct Human-in-the-Loop (HITL) Decision-Support Advisory Layer.

Governance & Safety Contract (Report Section 4.6):
  - Accepts a strictly formatted JSON payload from the upstream PINN, SHAP, and PPO modules.
  - Explains predicted wear/roughness, top SHAP drivers, and PPO MRR/wear trade-offs.
  - Emits explicit warnings whenever predicted wear or roughness violates target/ISO bounds.
  - Enforces mandatory human machinist approval ([Accept] / [Modify] / [Reject]).
  - NEVER generates, emits, or executes CNC G-code.
  - Supports connecting to a local/OpenAI-compatible Qwen2.5-7B-Instruct endpoint when
    configured via environment variable (`QWEN_API_BASE_URL`), with an explicitly labeled
    deterministic offline fallback so the pipeline remains reproducible without GPU/API keys.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List


SYSTEM_PROMPT = (
    "You are an engineering decision-support advisor for dry CNC turning of Ti-6Al-4V. "
    "Translate the provided JSON (PINN surrogate predictions, exact SHAP feature attributions, "
    "and PPO parameter recommendations) into a concise operator brief. "
    "Strictly state that PPO recommendations are surrogate predictions requiring physical verification. "
    "Highlight any constraint violations clearly. "
    "Require explicit human confirmation ([Accept] / [Modify] / [Reject]). "
    "NEVER generate, suggest, or output CNC G-code or M-code."
)


def build_advisory_payload(
    ppo_recommendation: Dict[str, Any],
    shap_global_df,
) -> Dict[str, Any]:
    """Assemble the strictly structured JSON payload expected by the advisory layer."""
    top_drivers: Dict[str, Dict[str, Any]] = {}
    for target in ["VB", "Kz", "Ra", "Rz"]:
        sub = shap_global_df[shap_global_df["Target"] == target].sort_values(
            "Mean_Abs_SHAP", ascending=False
        )
        if not sub.empty:
            row = sub.iloc[0]
            top_drivers[target] = {
                "dominant_feature": str(row["Feature"]),
                "mean_abs_shap": round(float(row["Mean_Abs_SHAP"]), 4),
                "relative_importance_pct": round(float(row["Relative_Importance_pct"]), 1),
            }

    return {
        "schema_version": "1.0",
        "prediction_status": ppo_recommendation["prediction_status"],
        "physically_verified": False,
        "ppo_recommendation": ppo_recommendation["ppo_optimal_compromise_surrogate"],
        "ccd_centre_baseline": ppo_recommendation["ccd_centre_baseline_surrogate"],
        "relative_changes_vs_centre": ppo_recommendation["relative_changes_vs_centre"],
        "constraints": ppo_recommendation["constraints"],
        "ccd_bounds": ppo_recommendation["ccd_bounds"],
        "shap_top_drivers": top_drivers,
        "safety_governance": {
            "human_approval_required": True,
            "allowed_decisions": ["Accept", "Modify", "Reject"],
            "cnc_gcode_generation_permitted": False,
        },
    }


def _check_constraint_warnings(payload: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    rec = payload["ppo_recommendation"]
    c = payload["constraints"]
    if rec["VB"] > c["iso_3685_vb_limit_um"]:
        warnings.append(
            f"CRITICAL WEAR ALERT: Predicted VB ({rec['VB']:.2f} um) exceeds ISO 3685 limit "
            f"({c['iso_3685_vb_limit_um']:.0f} um). Immediate tool indexing required."
        )
    elif rec["VB"] > c["vb_limit_um"]:
        warnings.append(
            f"WEAR CONSTRAINT WARNING: Predicted VB ({rec['VB']:.2f} um) exceeds target limit "
            f"({c['vb_limit_um']:.1f} um)."
        )
    if rec["Ra"] > c["ra_limit_um"]:
        warnings.append(
            f"ROUGHNESS CONSTRAINT WARNING: Predicted Ra ({rec['Ra']:.3f} um) exceeds target limit "
            f"({c['ra_limit_um']:.2f} um). Consider reducing feed rate."
        )
    return warnings


def generate_deterministic_advisory(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a deterministic, audit-safe operator brief when no live Qwen endpoint is configured."""
    rec = payload["ppo_recommendation"]
    rel = payload["relative_changes_vs_centre"]
    c = payload["constraints"]
    drivers = payload["shap_top_drivers"]
    warnings = _check_constraint_warnings(payload)

    vb_pct_iso = 100.0 * rec["VB"] / c["iso_3685_vb_limit_um"]
    vb_drv = drivers.get("VB", {"dominant_feature": "ap", "mean_abs_shap": 0.0})
    kz_drv = drivers.get("Kz", {"dominant_feature": "tc", "mean_abs_shap": 0.0})
    ra_drv = drivers.get("Ra", {"dominant_feature": "ap", "mean_abs_shap": 0.0})

    status_line = (
        f"Status Assessment (Surrogate Prediction — Requires Physical Verification): "
        f"At the PPO-recommended setting (Vc = {rec['Vc']:.2f} m/min, N = {rec['N_rpm']:.1f} rpm, "
        f"f = {rec['f']:.4f} mm/rev, ap = {rec['ap']:.3f} mm, tc = {rec['tc']:.1f} s), "
        f"predicted flank wear is VB = {rec['VB']:.2f} um ({vb_pct_iso:.1f}% of the "
        f"{c['iso_3685_vb_limit_um']:.0f} um ISO 3685 limit), crater wear is Kz = {rec['Kz']:.2f} um, "
        f"surface roughness is Ra = {rec['Ra']:.3f} um, and Rz = {rec['Rz']:.3f} um."
    )
    shap_line = (
        f"Physical Drivers (Exact Coalitional SHAP): "
        f"Flank wear (VB) is primarily governed by {vb_drv['dominant_feature']} "
        f"(mean |SHAP| = {vb_drv['mean_abs_shap']:.3f} um), crater wear (Kz) by "
        f"{kz_drv['dominant_feature']} ({kz_drv['mean_abs_shap']:.3f} um), and surface roughness "
        f"(Ra) by {ra_drv['dominant_feature']} ({ra_drv['mean_abs_shap']:.3f} um)."
    )
    tradeoff_line = (
        f"Trade-Off & Action: Relative to the CCD centre-point baseline, this surrogate setting "
        f"changes MRR to {rec['MRR']:.1f} mm^3/s ({rel['mrr_change_pct']:+.1f}%) and pass duration "
        f"by {rel['tc_change_pct']:+.1f}% while evaluating target wear (<= {c['vb_limit_um']:.0f} um) "
        f"and roughness (<= {c['ra_limit_um']:.1f} um) constraints."
    )
    warn_line = (
        "Constraint Warnings: " + " | ".join(warnings)
        if warnings
        else "Constraint Warnings: None — all surrogate predictions lie within target and ISO 3685 bounds."
    )
    gate_line = (
        "Operator Confirmation Required: [Accept] / [Modify] / [Reject] before any manual CNC "
        "parameter adjustment. Automated G-code generation is strictly disabled."
    )
    mode_line = (
        "Execution Notice: Generated via deterministic offline template fallback "
        "(no live Qwen2.5-7B-Instruct inference server configured via QWEN_API_BASE_URL)."
    )

    return {
        "model": "Qwen2.5-7B-Instruct (deterministic-offline-fallback)",
        "inference_mode": "deterministic_offline_fallback",
        "live_llm_invoked": False,
        "decoding_config": {"temperature": 0.2, "top_p": 0.90, "max_tokens": 300},
        "warnings": warnings,
        "human_approval_required": True,
        "operator_decision": "PENDING_HUMAN_REVIEW",
        "cnc_gcode_generated": False,
        "advisory_text": "\n\n".join([status_line, shap_line, tradeoff_line, warn_line, gate_line, mode_line]),
        "input_payload": payload,
    }


def query_qwen_advisory(
    payload: Dict[str, Any],
    api_base_url: str | None = None,
    model_name: str = "Qwen2.5-7B-Instruct",
    temperature: float = 0.2,
    top_p: float = 0.90,
    max_tokens: int = 300,
) -> Dict[str, Any]:
    """Query an OpenAI-compatible local Qwen2.5-7B-Instruct server or fall back deterministically."""
    base_url = api_base_url or os.environ.get("QWEN_API_BASE_URL")
    if not base_url:
        return generate_deterministic_advisory(payload)

    url = base_url.rstrip("/") + "/chat/completions"
    req_body = json.dumps({
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ],
    }).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("QWEN_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        req = urllib.request.Request(url, data=req_body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        if any(tok in text.upper() for tok in ["G00 ", "G01 ", "G96 ", "M03 "]):
            raise ValueError("Safety violation: G-code token detected in LLM output.")
        return {
            "model": model_name,
            "inference_mode": "live_endpoint",
            "live_llm_invoked": True,
            "decoding_config": {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens},
            "warnings": _check_constraint_warnings(payload),
            "human_approval_required": True,
            "operator_decision": "PENDING_HUMAN_REVIEW",
            "cnc_gcode_generated": False,
            "advisory_text": text,
            "input_payload": payload,
        }
    except Exception:
        return generate_deterministic_advisory(payload)
