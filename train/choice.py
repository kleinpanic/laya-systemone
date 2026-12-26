"""The rule that picks one model from the development results. The trainer and the gate both use this one copy."""

TIE = 0.005


def chosen(table):
    """The entry to keep: within TIE of the best score on unseen tasks, the one with the most starting weights.

    Its log loss must not be above that of the starting weights, which are always in the table as share 0.
    """
    limit = next(e["log_loss"] for e in table if e["share"] == 0)
    fair = [e for e in table if e["log_loss"] <= limit]
    best = max(e["score"] for e in fair)
    return min((e for e in fair if e["score"] >= best - TIE), key=lambda e: (e["share"], -e["score"]))
