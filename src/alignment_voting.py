"""BLAST target voting for one RNA and one GO aspect."""


def score_hits(hits, labels):
    """Return term scores before GO propagation and the separate MaxSeqID."""
    targets = hits.sort_values(
        ["target", "bitscore"], ascending=[True, False]
    ).drop_duplicates("target")

    # The five-target limit applies only to the sequence identity statistic.
    top = targets.sort_values("bitscore", ascending=False).head(5)
    total_bits = top["bitscore"].sum()
    seqid = 0.0
    if total_bits > 0:
        identity = top["nident"] / top[["qlen", "slen"]].min(axis=1)
        seqid = (identity * top["bitscore"]).sum() / total_bits

    fraction = targets["nident"] / targets[["qlen", "slen"]].max(axis=1)
    weights = targets["bitscore"] * fraction
    total = weights.sum()
    if total <= 0:
        return {}, seqid

    # Unannotated targets still contribute to the denominator.
    votes = {}
    for target, weight in zip(targets["target"], weights):
        for term in labels.get(target, ()):
            votes[term] = votes.get(term, 0.0) + weight
    return {term: vote / total for term, vote in votes.items()}, seqid
