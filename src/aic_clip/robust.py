from __future__ import annotations

import math

import torch


def l2_normalize(tensor: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(eps)


def class_prototypes(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute normalized class means without moving data between devices."""
    features = l2_normalize(features.float())
    if sample_weights is None:
        sample_weights = torch.ones(len(features), device=features.device)
    sample_weights = sample_weights.to(device=features.device, dtype=features.dtype)

    sums = torch.zeros(
        num_classes,
        features.shape[1],
        dtype=features.dtype,
        device=features.device,
    )
    sums.index_add_(0, labels, features * sample_weights[:, None])
    counts = torch.zeros(num_classes, dtype=features.dtype, device=features.device)
    counts.index_add_(0, labels, sample_weights)
    if bool((counts <= 0).any()):
        missing = torch.where(counts <= 0)[0].tolist()
        raise ValueError(f"Classes without prototype samples: {missing[:20]}")
    return l2_normalize(sums / counts[:, None])


def prototype_scores(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return own score, best competing score, margin, and competing class."""
    features = l2_normalize(features.float())
    prototypes = l2_normalize(prototypes.float())
    num_classes, prototypes_per_class, feature_dim = prototypes.shape
    if features.shape[1] != feature_dim:
        raise ValueError("Feature and prototype dimensions differ")

    flat_prototypes = prototypes.reshape(num_classes * prototypes_per_class, feature_dim)
    own_parts: list[torch.Tensor] = []
    other_parts: list[torch.Tensor] = []
    competitor_parts: list[torch.Tensor] = []

    for start in range(0, len(features), chunk_size):
        stop = min(start + chunk_size, len(features))
        class_scores = (features[start:stop] @ flat_prototypes.T).reshape(
            stop - start, num_classes, prototypes_per_class
        ).amax(dim=2)
        batch_labels = labels[start:stop]
        own = class_scores.gather(1, batch_labels[:, None]).squeeze(1)
        competing_scores = class_scores.clone()
        competing_scores.scatter_(1, batch_labels[:, None], float("-inf"))
        other, competitor = competing_scores.max(dim=1)
        own_parts.append(own)
        other_parts.append(other)
        competitor_parts.append(competitor)

    own_scores = torch.cat(own_parts)
    other_scores = torch.cat(other_parts)
    competitors = torch.cat(competitor_parts)
    return own_scores, other_scores, own_scores - other_scores, competitors


def classwise_robust_z(
    values: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    eps: float = 1e-4,
    clip: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Median/MAD standardization independently inside every observed class."""
    standardized = torch.empty_like(values, dtype=torch.float32)
    medians = torch.empty(num_classes, dtype=torch.float32, device=values.device)
    scales = torch.empty_like(medians)

    for class_index in range(num_classes):
        mask = labels == class_index
        class_values = values[mask].float()
        if len(class_values) == 0:
            raise ValueError(f"Class {class_index} has no samples")
        median = class_values.median()
        mad = (class_values - median).abs().median()
        scale = 1.4826 * mad
        if float(scale) < eps:
            scale = class_values.std(unbiased=False).clamp_min(eps)
        standardized[mask] = ((class_values - median) / scale).clamp(-clip, clip)
        medians[class_index] = median
        scales[class_index] = scale
    return standardized, medians, scales


def select_classwise_core(
    scores: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    fraction: float,
    min_per_class: int,
) -> torch.Tensor:
    if not 0 < fraction <= 1:
        raise ValueError("core fraction must be in (0, 1]")
    selected = torch.zeros(len(scores), dtype=torch.bool, device=scores.device)
    for class_index in range(num_classes):
        indices = torch.where(labels == class_index)[0]
        if len(indices) == 0:
            raise ValueError(f"Class {class_index} has no samples")
        count = min(len(indices), max(min_per_class, math.ceil(len(indices) * fraction)))
        local = torch.topk(scores[indices], k=count, largest=True).indices
        selected[indices[local]] = True
    return selected


def _spherical_kmeans(features: torch.Tensor, clusters: int, iterations: int) -> torch.Tensor:
    features = l2_normalize(features.float())
    if len(features) == 0:
        raise ValueError("Cannot cluster an empty feature set")
    if clusters <= 1 or len(features) == 1:
        return l2_normalize(features.mean(dim=0, keepdim=True)).repeat(clusters, 1)

    effective_clusters = min(clusters, len(features))
    mean = l2_normalize(features.mean(dim=0, keepdim=True))[0]
    first_index = torch.argmax(features @ mean)
    centroid_list = [features[first_index]]
    best_similarity = features @ centroid_list[0]
    for _ in range(1, effective_clusters):
        next_index = torch.argmin(best_similarity)
        centroid_list.append(features[next_index])
        best_similarity = torch.maximum(best_similarity, features @ centroid_list[-1])
    centroids = torch.stack(centroid_list)

    for _ in range(iterations):
        assignments = torch.argmax(features @ centroids.T, dim=1)
        updated: list[torch.Tensor] = []
        for cluster_index in range(effective_clusters):
            members = features[assignments == cluster_index]
            updated.append(
                centroids[cluster_index]
                if len(members) == 0
                else l2_normalize(members.mean(dim=0, keepdim=True))[0]
            )
        new_centroids = torch.stack(updated)
        if torch.allclose(new_centroids, centroids, atol=1e-5, rtol=1e-4):
            centroids = new_centroids
            break
        centroids = new_centroids

    if effective_clusters < clusters:
        centroids = torch.cat(
            [centroids, centroids[:1].repeat(clusters - effective_clusters, 1)], dim=0
        )
    return l2_normalize(centroids)


def multi_prototypes(
    features: torch.Tensor,
    labels: torch.Tensor,
    core_mask: torch.Tensor,
    num_classes: int,
    prototypes_per_class: int,
    iterations: int,
) -> torch.Tensor:
    result: list[torch.Tensor] = []
    for class_index in range(num_classes):
        members = features[(labels == class_index) & core_mask]
        if len(members) == 0:
            members = features[labels == class_index]
        result.append(_spherical_kmeans(members, prototypes_per_class, iterations))
    return torch.stack(result)


def estimate_prototype_trust(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    *,
    core_fraction: float = 0.3,
    min_core_per_class: int = 20,
    prototypes_per_class: int = 2,
    kmeans_iterations: int = 8,
    own_weight: float = 0.5,
    margin_weight: float = 0.5,
    trust_center: float = 0.0,
    trust_temperature: float = 1.0,
    min_trust: float = 0.05,
    chunk_size: int = 4096,
) -> dict[str, torch.Tensor]:
    """Two-pass robust trust estimation using classwise prototype competition."""
    features = l2_normalize(features.float())
    initial = class_prototypes(features, labels, num_classes)[:, None, :]
    initial_own, _, initial_margin, _ = prototype_scores(
        features, labels, initial, chunk_size
    )
    initial_own_z, _, _ = classwise_robust_z(initial_own, labels, num_classes)
    initial_margin_z, _, _ = classwise_robust_z(initial_margin, labels, num_classes)
    seed_score = own_weight * initial_own_z + margin_weight * initial_margin_z
    core_mask = select_classwise_core(
        seed_score,
        labels,
        num_classes,
        fraction=core_fraction,
        min_per_class=min_core_per_class,
    )

    prototypes = multi_prototypes(
        features,
        labels,
        core_mask,
        num_classes,
        prototypes_per_class,
        kmeans_iterations,
    )
    own, other, margin, competitor = prototype_scores(
        features, labels, prototypes, chunk_size
    )
    own_z, own_median, own_scale = classwise_robust_z(own, labels, num_classes)
    margin_z, margin_median, margin_scale = classwise_robust_z(
        margin, labels, num_classes
    )
    combined = own_weight * own_z + margin_weight * margin_z
    trust = torch.sigmoid((combined - trust_center) / trust_temperature)
    trust = trust.clamp(min=min_trust, max=1.0)

    return {
        "trust": trust,
        "core_mask": core_mask,
        "prototypes": prototypes,
        "own_score": own,
        "other_score": other,
        "margin": margin,
        "competitor": competitor,
        "own_median": own_median,
        "own_scale": own_scale,
        "margin_median": margin_median,
        "margin_scale": margin_scale,
    }
