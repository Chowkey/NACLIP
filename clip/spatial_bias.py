"""Content-dependent weighting of NACLIP's Gaussian attention bonus."""
import math

import torch


def validate_guidance(tau, temperature, epsilon):
    if not math.isfinite(tau) or not -1 <= tau <= 1:
        raise ValueError('guidance_tau must be finite and within [-1, 1]')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('guidance_temperature must be finite and positive')
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('guidance_epsilon must be finite and positive')


def feature_guided_bias(gaussian, features, tau, temperature, epsilon=1e-6):
    """Return [B, N+1, N+1] bias; features are [N+1, B, D].

    Use raw penultimate-block outputs before the final block's layer norm,
    excluding the CLS token. Compute cosine similarity in float32 even for
    half-precision CLIP. Preserve the baseline's zero CLS row and column.
    Only the fixed Gaussian may be cached; these weights depend on each image.
    """
    validate_guidance(tau, temperature, epsilon)
    patches = features[1:].permute(1, 0, 2).float()
    dot = torch.bmm(patches, patches.transpose(1, 2))
    norms = patches.norm(dim=-1)
    cosine = dot / (norms.unsqueeze(2) * norms.unsqueeze(1) + epsilon)
    gate = torch.sigmoid((cosine.clamp(-1, 1) - tau) / temperature)
    bias = gaussian.expand(features.shape[1], -1, -1).clone()
    bias[:, 1:, 1:] *= gate.to(bias.dtype)
    return bias


def entropy_guided_bias(gaussian, attention_logits, epsilon=1e-6):
    """Scale each query's Gaussian bias by its raw key-key attention entropy.

    ``attention_logits`` has shape [batch*heads, N+1, N+1] and is measured
    before adding the Gaussian term. The CLS token is excluded from the
    entropy calculation and the returned bias keeps the zero CLS row/column.
    Diffuse patch queries receive the full local Gaussian; focused queries
    receive proportionally less. Computation is kept in float32 for fp16 CLIP.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if attention_logits.ndim != 3 or attention_logits.shape[-1] != attention_logits.shape[-2]:
        raise ValueError('attention_logits must have shape [batch*heads, tokens, tokens]')
    n_patches = attention_logits.shape[-1] - 1
    if n_patches < 2:
        raise ValueError('entropy-guided bias requires at least two image patches')

    patch_logits = attention_logits[:, 1:, 1:].float()
    probabilities = torch.softmax(patch_logits, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(epsilon).log()).sum(dim=-1)
    normalized_entropy = (entropy / math.log(n_patches)).clamp_(0.0, 1.0)

    bias = gaussian.expand(attention_logits.shape[0], -1, -1).clone()
    bias[:, 1:, 1:] *= normalized_entropy.unsqueeze(-1).to(bias.dtype)
    return bias


def local_patch_mask(grid, radius, device):
    """Select non-self patch pairs within the radius, in token order."""
    rows, cols = grid
    coordinates = torch.stack(torch.meshgrid(
        torch.arange(rows, device=device),
        torch.arange(cols, device=device), indexing='ij'), dim=-1).reshape(-1, 2)
    squared_distance = (coordinates[:, None] - coordinates[None, :]).square().sum(dim=-1)
    return (squared_distance > 0) & (squared_distance <= radius ** 2)


def patch_cosine_similarity(features):
    """Compute within-image cosine similarities for the non-CLS tokens."""
    patches = torch.nn.functional.normalize(features[1:].transpose(0, 1).float(), dim=-1)
    return torch.bmm(patches, patches.transpose(1, 2)).clamp(-1, 1)


def amplify_gaussian_bias(gaussian, features, neighborhood):
    """Add G * max(cosine, 0) to nearby non-self patch pairs."""
    similarity = patch_cosine_similarity(features).clamp_min(0)
    extra = gaussian[:, 1:, 1:].float() * similarity.masked_fill(~neighborhood, 0)
    bias = gaussian.expand(features.shape[1], -1, -1).clone()
    bias[:, 1:, 1:] = (gaussian[:, 1:, 1:] + extra).to(bias.dtype)
    return bias


def redistribute_local_attention(attention, features, neighborhood):
    """Redistribute each head's local attention, preserving its local mass.

    Attention is [batch*heads, tokens, tokens], flattened batch first.
    Features are raw penultimate-block outputs [tokens, batch, width].
    Index zero is CLS in both tensors. Perform normalization in float32.
    """
    tokens, batch, _ = features.shape
    affinity = (patch_cosine_similarity(features) + 1) * 0.5

    grouped = attention.reshape(batch, -1, tokens, tokens)
    original = grouped[:, :, 1:, 1:].float()
    local = original.masked_fill(~neighborhood, 0)
    mass = local.sum(dim=-1, keepdim=True)
    weighted = local * affinity.unsqueeze(1)
    denominator = weighted.sum(dim=-1, keepdim=True)
    has_weight = denominator > 0
    safe_denominator = torch.where(has_weight, denominator, 1.0)
    result = grouped.clone()
    result[:, :, 1:, 1:] = torch.where(
        neighborhood & has_weight, weighted / safe_denominator * mass, original
    ).to(attention.dtype)
    return result.reshape_as(attention)


def shared_neighbor_bonus(attention):
    """Compare outgoing attention profiles after excluding self and CLS."""
    profiles = attention[:, 1:, 1:].float().clone()
    profiles.diagonal(dim1=-2, dim2=-1).zero_()
    profiles = torch.nn.functional.normalize(profiles, dim=-1)
    similarity = torch.bmm(profiles, profiles.transpose(1, 2)).clamp(0, 1)
    similarity.diagonal(dim1=-2, dim2=-1).zero_()
    return torch.nn.functional.pad(similarity.to(attention.dtype), (1, 0, 1, 0))
