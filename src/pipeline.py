import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "packets_per_sec",
    "failed_auth_ratio",
    "avg_payload_bytes",
    "session_duration_sec",
    "unique_ports_probed",
]


@dataclass
class ClusteringResult:
    """Summary of SSH attack clustering."""

    dataframe: pd.DataFrame
    inertia: float
    silhouette: float
    cluster_counts: dict[int, int]


def generate_ssh_packet_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic SSH network packet telemetry for clustering."""
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    quarter = n_samples // 4
    rem = n_samples - (half + quarter)

    brute_force = np.column_stack([
        rng.normal(120, 20, half),
        rng.uniform(0.85, 1.0, half),
        rng.normal(96, 12, half),
        rng.normal(4.0, 1.5, half),
        rng.integers(1, 3, half),
    ])
    credential_stuffing = np.column_stack([
        rng.normal(45, 10, quarter),
        rng.uniform(0.6, 0.85, quarter),
        rng.normal(140, 20, quarter),
        rng.normal(18.0, 4.0, quarter),
        rng.integers(1, 5, quarter),
    ])
    recon_scan = np.column_stack([
        rng.normal(200, 35, rem),
        rng.uniform(0.9, 1.0, rem),
        rng.normal(64, 8, rem),
        rng.normal(1.2, 0.5, rem),
        rng.integers(15, 60, rem),
    ])

    data = np.vstack([brute_force, credential_stuffing, recon_scan])
    data = np.clip(data, a_min=0.0, a_max=None)
    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def cluster_ssh_attacks(
    df: pd.DataFrame,
    n_clusters: int = 3,
    seed: int = 42,
) -> ClusteringResult:
    """Scale features and cluster SSH traffic patterns using KMeans."""
    features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    labels = model.fit_predict(scaled)

    out = df.copy()
    out["cluster"] = labels
    sil = float(silhouette_score(scaled, labels)) if n_clusters > 1 and len(df) > n_clusters else 0.0
    counts = out["cluster"].value_counts().sort_index().to_dict()

    return ClusteringResult(
        dataframe=out,
        inertia=float(model.inertia_),
        silhouette=sil,
        cluster_counts={int(k): int(v) for k, v in counts.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster SSH attack patterns with KMeans.")
    parser.add_argument("--samples", type=int, default=3000, help="Number of synthetic samples.")
    parser.add_argument("--clusters", type=int, default=3, help="Number of KMeans clusters.")
    args = parser.parse_args()

    df = generate_ssh_packet_data(n_samples=args.samples)
    result = cluster_ssh_attacks(df, n_clusters=args.clusters)
    print(f"Samples: {len(result.dataframe)} | Clusters: {args.clusters}")
    print(f"Inertia: {result.inertia:.2f} | Silhouette: {result.silhouette:.4f}")
    print(f"Cluster distribution: {result.cluster_counts}")


if __name__ == "__main__":
    main()
