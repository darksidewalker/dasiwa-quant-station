from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ConsensusStats:
    groups: int = 0
    singleton_groups: int = 0
    rejected_contributors: int = 0
    equal_weight_fallbacks: int = 0


def check_consensus_preset(payload) -> None:
    """Balanced is the only weighting left; never run another one under its old name."""
    name = payload.get("consensus_preset")
    if name not in (None, "", "balanced"):
        raise ValueError(f"consensus_preset {name!r} was removed; consensus always uses the former 'balanced' weighting")


def factor_delta_rows(handle, down_key, up_key, start, end, kind, device):
    """Bound factor reconstruction before allocating contributor deltas."""
    first = handle.get_tensor(down_key).to(device=device, dtype=torch.float32)
    if kind == 'lokr':
        second = handle.get_tensor(up_key).to(device=device, dtype=torch.float32)
        indices = torch.arange(start, end, device=device)
        return (first[indices // second.shape[0], :, None] *
                second[indices % second.shape[0], None, :]).reshape(end-start, -1)
    second = handle.get_slice(up_key)[start:end].to(device=device, dtype=torch.float32)
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError('Only 2D LoRA tensors are supported initially')
    return second @ first


def merge_consensus_rows(
    contributors: torch.Tensor,
    *,
    return_stats: bool = False,
    row_batch_size: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, ConsensusStats]:
    if contributors.ndim != 3 or contributors.shape[0] == 0:
        raise ValueError("contributors must have shape [contributors, rows, features]")
    if row_batch_size < 0:
        raise ValueError('row_batch_size must be non-negative')
    if row_batch_size and contributors.shape[1] > row_batch_size:
        result = torch.empty(contributors.shape[1:], device=contributors.device, dtype=torch.float32)
        stats = ConsensusStats()
        for start in range(0, contributors.shape[1], row_batch_size):
            end = start + row_batch_size
            batch, batch_stats = merge_consensus_rows(contributors[:, start:end], return_stats=True)
            result[start:end] = batch
            for field in vars(stats):
                setattr(stats, field, getattr(stats, field) + getattr(batch_stats, field))
        return (result, stats) if return_stats else result
    work = contributors.to(torch.float32)
    stats = ConsensusStats(groups=int(work.shape[1]))
    if work.shape[0] == 1:
        stats.singleton_groups = int(work.shape[1])
        result = work[0].clone()
        return (result, stats) if return_stats else result

    consensus = torch.quantile(work, 0.5, dim=0)
    similarities = (
        F.normalize(work, p=2, dim=2, eps=1e-8)
        * F.normalize(consensus, p=2, dim=1, eps=1e-8).unsqueeze(0)
    ).sum(dim=2)
    stats.rejected_contributors = int((similarities < 0).sum().item())
    safe = similarities.clamp(min=0.0, max=1.0)
    # Favor agreement with the median, but damp near-duplicates so no LoRA dominates.
    weights = safe.square() * (1.5 - safe).pow(4)
    sums = weights.sum(dim=0, keepdim=True)
    fallback = sums <= 0
    stats.equal_weight_fallbacks = int(fallback.sum().item())
    normalized = weights / sums.clamp_min(1e-8)
    normalized = torch.where(
        fallback.expand_as(normalized),
        torch.full_like(normalized, 1.0 / work.shape[0]),
        normalized,
    )
    merged = (work * normalized.unsqueeze(2)).sum(dim=0)
    # Averaging shrinks rows; restore the contributors' mean row norm.
    target_norm = torch.linalg.vector_norm(work, dim=2).mean(dim=0)
    merged_norm = torch.linalg.vector_norm(merged, dim=1)
    scale = torch.where(
        merged_norm > 0,
        target_norm / merged_norm.clamp_min(1e-8),
        torch.ones_like(merged_norm),
    )
    merged *= scale.unsqueeze(1)
    return (merged, stats) if return_stats else merged
