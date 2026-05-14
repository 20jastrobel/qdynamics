#!/usr/bin/env python3
"""Build manuscript-facing numerical claim digests from existing artifacts.

This script is intentionally conservative. It extracts only metrics that are
present in stable JSON artifacts and emits both a machine-readable digest and a
short Markdown note for Paper I / Paper II red placeholder fills.

It does not infer missing fidelity, shot, or high-cutoff quantities from energy
rows, and it does not use exact-reference fields as controller decision data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / "MATH" / "paper_facing" / "claim_numbers" / "generated"

STATIC_ROWS = REPO / "artifacts" / "agent_runs" / "20260504_phys765_static_paper_l2_v1" / "paper_l2_rows.json"
STATIC_SUMMARY = REPO / "artifacts" / "agent_runs" / "20260504_phys765_static_paper_l2_v1" / "paper_l2_summary.json"
DYN_METRICS = REPO / "plots" / "main_condensed_tentative_20260502" / "tentative_metrics.json"
DYN_ABLATIONS = REPO / "tmp" / "dyn_controller_cost_smoke" / "tab_dyn_ablation_matrix.json"
DYN_CLAIMS = REPO / "tmp" / "dyn_controller_cost_smoke" / "tab_dyn_claims.json"

STATIC_CASES = ["hh_L2_strong_canonical", "hh_L2_weak_diagnostic"]
STATIC_METHOD_GROUPS: dict[str, list[str]] = {
    "fixed ansatz VQE": ["hh_hva_termwise_vqe"],
    "append-only ADAPT limit": ["hh_adapt_paop_lf_std_legacy"],
    "qubit/QEB-ADAPT": ["hh_adapt_qeb_sq_lf_std_legacy"],
    "TETRIS/CEO-style ADAPT": [
        "hh_adapt_tetris_paop_lf_std_phase3",
        "hh_adapt_ceo_paop_lf_std_phase3",
    ],
    "SNAKE": ["hh_adapt_full_meta_legacy"],
}

METRIC_FIELDS = {
    "mean_abs_energy": "delta_E_abs",
    "two_qubit_count": "static_compiled_2q",
    "compiled_depth": "static_compiled_depth",
    "compiled_size": "static_compiled_size",
    "abstract_depth": "static_abstract_depth",
    "abstract_size": "static_abstract_size",
    "parameters": "num_parameters",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def safe_mean(values: Iterable[Any]) -> float | None:
    vals = [float(v) for v in values if finite(v)]
    return mean(vals) if vals else None


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def snake_route_a_evidence_ready(row: Mapping[str, Any]) -> bool:
    route = row.get("static_route_identity")
    return isinstance(route, dict) and bool(route.get("canonical_snake_eligible", False))


def pct_reduction(new: float | None, old: float | None) -> float | None:
    if new is None or old in (None, 0):
        return None
    return 100.0 * (old - new) / old


def sig(x: float | None, ndigits: int = 3) -> str:
    if x is None:
        return "--"
    if x == 0:
        return "0"
    ax = abs(x)
    if 1e-3 <= ax < 1e3:
        return f"{x:.{ndigits}g}"
    mant, exp = f"{x:.{ndigits-1}e}".split("e")
    return f"{float(mant):g}e{int(exp)}"


def latex_sci(x: float | None, ndigits: int = 3) -> str:
    if x is None:
        return "--"
    if x == 0:
        return "$0$"
    ax = abs(x)
    if 1e-3 <= ax < 1e3:
        if float(x).is_integer() and abs(x) >= 10:
            return f"${int(round(x))}$"
        return f"${x:.{ndigits}g}$"
    mant, exp = f"{x:.{ndigits-1}e}".split("e")
    mant_f = float(mant)
    return f"${mant_f:g}\\!\\times\\!10^{{{int(exp)}}}$"


def group_static_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, Any] = {}
    for label, method_ids in STATIC_METHOD_GROUPS.items():
        case_metrics: dict[str, dict[str, float | None]] = {}
        case_rows: dict[str, list[dict[str, Any]]] = {}
        for case in STATIC_CASES:
            selected = [
                r for r in rows
                if r.get("case_id") == case
                and r.get("method_id") in method_ids
                and r.get("status") == "ok"
                and r.get("static_compile_status") == "ok"
            ]
            if label == "SNAKE":
                selected = [r for r in selected if snake_route_a_evidence_ready(r)]
            case_rows[case] = selected
            case_metrics[case] = {
                out_key: safe_mean(r.get(field) for r in selected)
                for out_key, field in METRIC_FIELDS.items()
            }
        grouped[label] = {
            "method_ids": method_ids,
            "case_count": sum(1 for v in case_rows.values() if v),
            "cases": case_metrics,
            "means": {
                out_key: safe_mean(case_metrics[c][out_key] for c in STATIC_CASES)
                for out_key in METRIC_FIELDS
            },
            "quality_statuses": sorted({
                str(r.get("quality_status"))
                for rs in case_rows.values() for r in rs if r.get("quality_status") is not None
            }),
            "paper_roles": sorted({
                str(r.get("paper_role"))
                for rs in case_rows.values() for r in rs if r.get("paper_role") is not None
            }),
            "route_identity_gate": (
                {
                    "required": "static_route_identity.canonical_snake_eligible == true",
                    "passed_row_count": sum(len(v) for v in case_rows.values()),
                }
                if label == "SNAKE"
                else {"required": False}
            ),
        }
    return grouped


def static_digest() -> dict[str, Any]:
    rows = load_json(STATIC_ROWS)
    summary = load_json(STATIC_SUMMARY)
    grouped = group_static_rows(rows)
    ours = grouped["SNAKE"]["means"]

    competitors = {k: v for k, v in grouped.items() if k != "SNAKE" and v["means"]["mean_abs_energy"] is not None}
    best_energy_label, best_energy = min(
        competitors.items(), key=lambda kv: kv[1]["means"]["mean_abs_energy"]
    )
    tetris = grouped["TETRIS/CEO-style ADAPT"]["means"]
    append_only = grouped["append-only ADAPT limit"]["means"]

    comparisons = {
        "vs_best_energy_competitor": {
            "competitor": best_energy_label,
            "energy_error_factor_lower": ratio(best_energy["means"]["mean_abs_energy"], ours["mean_abs_energy"]),
            "two_qubit_count_ratio_ours_to_competitor": ratio(ours["two_qubit_count"], best_energy["means"]["two_qubit_count"]),
            "compiled_depth_ratio_ours_to_competitor": ratio(ours["compiled_depth"], best_energy["means"]["compiled_depth"]),
            "compiled_size_ratio_ours_to_competitor": ratio(ours["compiled_size"], best_energy["means"]["compiled_size"]),
        },
        "vs_tetris_ceo_style": {
            "energy_error_factor_lower": ratio(tetris["mean_abs_energy"], ours["mean_abs_energy"]),
            "two_qubit_count_percent_reduction": pct_reduction(ours["two_qubit_count"], tetris["two_qubit_count"]),
            "compiled_depth_percent_reduction": pct_reduction(ours["compiled_depth"], tetris["compiled_depth"]),
            "compiled_size_percent_reduction": pct_reduction(ours["compiled_size"], tetris["compiled_size"]),
        },
        "vs_append_only_adapt": {
            "energy_error_factor_lower": ratio(append_only["mean_abs_energy"], ours["mean_abs_energy"]),
            "two_qubit_count_ratio_ours_to_competitor": ratio(ours["two_qubit_count"], append_only["two_qubit_count"]),
            "compiled_depth_ratio_ours_to_competitor": ratio(ours["compiled_depth"], append_only["compiled_depth"]),
            "compiled_size_ratio_ours_to_competitor": ratio(ours["compiled_size"], append_only["compiled_size"]),
        },
    }

    latex_rows = []
    for label in ["fixed ansatz VQE", "append-only ADAPT limit", "qubit/QEB-ADAPT", "TETRIS/CEO-style ADAPT", "SNAKE"]:
        m = grouped[label]["means"]
        latex_rows.append(
            "fermion--boson & "
            + label
            + " & \\tentative{"
            + latex_sci(m["mean_abs_energy"])
            + "} & \\placeholder{...} & -- & \\placeholder{...} & \\tentative{"
            + latex_sci(m["two_qubit_count"])
            + "} & \\placeholder{...} & \\tentative{"
            + latex_sci(m["compiled_depth"])
            + "} & -- \\\\"
        )

    return {
        "source_paths": [str(STATIC_ROWS.relative_to(REPO)), str(STATIC_SUMMARY.relative_to(REPO))],
        "scope": "Current artifact-derived Paper-I fill covers the two Hubbard--Holstein L=2 cases only: hh_L2_strong_canonical and hh_L2_weak_diagnostic.",
        "metric_support": {
            "energy": True,
            "compiled_two_qubit_count": True,
            "compiled_two_qubit_depth": False,
            "compiled_depth": True,
            "compiled_circuit_size": True,
            "static_fidelity": False,
            "high_cutoff_embedded_error": False,
            "shot_cost_proxy": False,
        },
        "summary_schema": summary.get("schema"),
        "method_groups": grouped,
        "comparisons": comparisons,
        "latex_fermion_boson_rows": latex_rows,
    }


def dynamic_digest() -> dict[str, Any]:
    metrics = load_json(DYN_METRICS)
    claims = load_json(DYN_CLAIMS)
    ablations = load_json(DYN_ABLATIONS)
    ctrl = metrics["controller_branch"]

    comparator_payload: dict[str, Any] = {}
    for label, key in [("Suzuki2", "suzuki2"), ("fixed HVA branch", "fixed_hva_branch")]:
        comp = metrics[key]
        comparator_payload[label] = {
            "raw": comp,
            "energy_error_factor_lower": ratio(comp.get("mean_abs_energy"), ctrl.get("mean_abs_energy")),
            "site_rms_factor_lower": ratio(comp.get("site_rms"), ctrl.get("site_rms")),
            "spectrum_error_factor_lower": ratio(comp.get("spec_error"), ctrl.get("spec_error")),
        }

    prune_pilot = ablations.get("prune_pilot")
    strict_rows = []
    for row in ablations.get("rows", []):
        strict_rows.append({
            "case_id": row.get("case_id"),
            "variant_id": row.get("variant_id"),
            "strict_decision_contract_passed": row.get("strict_decision_contract_passed"),
            "append_count": row.get("append_count"),
            "prune_count": row.get("prune_count"),
            "final_runtime_parameter_count": row.get("final_runtime_parameter_count"),
        })

    return {
        "source_paths": [
            str(DYN_METRICS.relative_to(REPO)),
            str(DYN_CLAIMS.relative_to(REPO)),
            str(DYN_ABLATIONS.relative_to(REPO)),
        ],
        "scope": "Paper-II filled dynamic table plus Hubbard--Holstein trajectory metrics and one explicit Hubbard A=0.2 prune pilot.",
        "trajectory_metrics": {"checkpoint_controller": ctrl, **{k: metrics[k] for k in metrics if k != "controller_branch"}},
        "comparisons": comparator_payload,
        "prune_pilot": prune_pilot,
        "strict_rows": strict_rows,
        "claims_table_row_count": claims.get("row_count"),
        "claims_table_status_counts": claims.get("status_counts"),
    }


def render_markdown(digest: dict[str, Any]) -> str:
    static = digest["paper_I_static"]
    dynamic = digest["paper_II_dynamic"]
    out: list[str] = []
    out.append("# Paper Claim Number Digest")
    out.append("")
    out.append("Generated from repository artifacts. Red manuscript values should be refreshed by rerunning this helper after new benchmark artifacts are locked.")
    out.append("")
    out.append("## Paper I: static scaffold construction")
    out.append("")
    out.append(f"Scope: {static['scope']}")
    out.append("")
    out.append("Supported metrics: energy error, compiled two-qubit count, and compiled circuit depth. Static two-qubit depth, fidelity, high-cutoff embedded error, and shot-cost proxy are not present in the current static rows.")
    out.append("")
    out.append("### Method means over current HH L2 surface")
    out.append("")
    out.append("| Method | mean |ΔE| | N2Q | compiled depth | circuit size | params |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for label, payload in static["method_groups"].items():
        m = payload["means"]
        out.append(
            f"| {label} | {sig(m['mean_abs_energy'])} | {sig(m['two_qubit_count'])} | {sig(m['compiled_depth'])} | {sig(m['compiled_size'])} | {sig(m['parameters'])} |"
        )
    out.append("")
    c = static["comparisons"]["vs_best_energy_competitor"]
    out.append(
        "- Against the best available non-SNAKE energy competitor "
        f"({c['competitor']}), SNAKE has {sig(c['energy_error_factor_lower'])}x lower mean same-cutoff energy error, "
        f"with {sig(c['two_qubit_count_ratio_ours_to_competitor'])}x two-qubit count and {sig(c['compiled_depth_ratio_ours_to_competitor'])}x compiled depth."
    )
    c = static["comparisons"]["vs_tetris_ceo_style"]
    out.append(
        "- Against the TETRIS/CEO-style rows, SNAKE has "
        f"{sig(c['energy_error_factor_lower'])}x lower mean same-cutoff energy error, "
        f"{sig(c['two_qubit_count_percent_reduction'])}% lower two-qubit count, "
        f"{sig(c['compiled_depth_percent_reduction'])}% lower compiled depth, and "
        f"{sig(c['compiled_size_percent_reduction'])}% lower circuit size."
    )
    c = static["comparisons"]["vs_append_only_adapt"]
    out.append(
        "- Against append-only ADAPT, SNAKE has "
        f"{sig(c['energy_error_factor_lower'])}x lower mean same-cutoff energy error, "
        f"with {sig(c['two_qubit_count_ratio_ours_to_competitor'])}x two-qubit count and {sig(c['compiled_depth_ratio_ours_to_competitor'])}x compiled depth."
    )
    out.append("")
    out.append("### LaTeX rows for the supported fermion--boson block")
    out.append("")
    out.append("```tex")
    out.extend(static["latex_fermion_boson_rows"])
    out.append("```")
    out.append("")
    out.append("## Paper II: checkpoint dynamics")
    out.append("")
    out.append(f"Scope: {dynamic['scope']}")
    out.append("")
    ctrl = dynamic["trajectory_metrics"]["checkpoint_controller"]
    out.append(
        f"Checkpoint branch trajectory metrics: mean |ΔE|={sig(ctrl['mean_abs_energy'])}, site RMS={sig(ctrl['site_rms'])}, spectrum error={sig(ctrl['spec_error'])}."
    )
    for label, c in dynamic["comparisons"].items():
        out.append(
            f"- Compared with {label}: {sig(c['energy_error_factor_lower'])}x lower mean energy error, "
            f"{sig(c['site_rms_factor_lower'])}x lower site-occupation RMS error, and "
            f"{sig(c['spectrum_error_factor_lower'])}x lower spectrum error."
        )
    pp = dynamic.get("prune_pilot") or {}
    if pp:
        pe = pp.get("prune_enabled", {})
        pn = pp.get("no_prune", {})
        pd = pp.get("delta_prune_minus_no_prune", {})
        out.append("")
        out.append(
            "Prune pilot: pruning accepts "
            f"{sig(pe.get('prune_count'))} deletions and ends with {sig(pe.get('final_params'))} parameters rather than "
            f"{sig(pn.get('final_params'))}; the mean energy-error change is {sig(pd.get('mean_abs_energy_total_error'))}."
        )
    out.append("")
    out.append("## Source paths")
    for p in static["source_paths"] + dynamic["source_paths"]:
        out.append(f"- `{p}`")
    out.append("")
    return "\n".join(out)


def main() -> None:
    digest = {
        "schema": "paper_claim_number_digest_v1",
        "paper_I_static": static_digest(),
        "paper_II_dynamic": dynamic_digest(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "paper_claim_number_digest.json").write_text(json.dumps(digest, indent=2, sort_keys=True) + "\n")
    (OUT_DIR / "paper_claim_number_digest.md").write_text(render_markdown(digest))
    print(OUT_DIR / "paper_claim_number_digest.json")
    print(OUT_DIR / "paper_claim_number_digest.md")


if __name__ == "__main__":
    main()
