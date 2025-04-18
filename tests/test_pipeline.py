from src.pipeline import cluster_ssh_attacks, generate_ssh_packet_data


def test_cluster_ssh_attacks():
    df = generate_ssh_packet_data(n_samples=600, seed=7)
    result = cluster_ssh_attacks(df, n_clusters=3, seed=7)
    assert len(result.dataframe) == 600
    assert "cluster" in result.dataframe.columns
    assert sum(result.cluster_counts.values()) == 600
    assert result.silhouette > 0.2
