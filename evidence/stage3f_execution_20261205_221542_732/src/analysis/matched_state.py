"""Metrics for compressors fed the same model/batch gradient and minority gradient."""
import torch

from src.analysis.gradient_analysis import compute_energy_retention, compute_direction_preservation


def sign_agreement(a, b, mask=None):
    # Exclude zero reference coordinates; dropped nonzero coordinates count as disagreements.
    valid = a != 0
    if mask is not None:
        valid &= mask
    if not bool(valid.any()):
        return float("nan")
    return float((a[valid].sign() == b[valid].sign()).float().mean().item())


def matched_state_metrics(g, h, result, residual_before, residual_after):
    q, indices = result.compressed_grad, result.selected_indices
    e0 = torch.zeros_like(g) if residual_before is None else residual_before
    e1 = torch.zeros_like(g) if residual_after is None else residual_after
    u = g + e0
    selected = torch.zeros_like(g, dtype=torch.bool)
    selected[indices] = True
    row = {
        "gradient_sign_agreement_all": sign_agreement(g, q),
        "gradient_sign_agreement_selected": sign_agreement(g, q, selected),
        "gradient_direction_cosine": compute_direction_preservation(g, q),
        "accumulated_direction_cosine": compute_direction_preservation(u, q),
        "residual_before_l2": float(e0.norm().item()),
        "residual_after_l2": float(e1.norm().item()),
        "residual_relative_to_gradient": float((e1.norm() / (g.norm() + 1e-12)).item()),
        "ef_conservation_error_l2": float((u - q - e1).norm().item()),
        "minority_present": h is not None,
        "selected_count": result.k,
    }
    row.update({k: float("nan") for k in (
        "minority_gradient_energy", "minority_energy_retention", "minority_direction_cosine",
        "minority_sign_agreement_all", "minority_sign_agreement_selected", "minority_residual_cosine")})
    if h is not None:
        row.update(
            minority_gradient_energy=float(h.square().sum().item()),
            minority_energy_retention=compute_energy_retention(h, indices),
            minority_direction_cosine=compute_direction_preservation(h, q),
            minority_sign_agreement_all=sign_agreement(h, q),
            minority_sign_agreement_selected=sign_agreement(h, q, selected),
            minority_residual_cosine=compute_direction_preservation(h, e1),
        )
    return row
