"""Coverage diagnostics based on already-known detected-fault sets, not ML predictions."""


# Count distinct detected faults after each successive pattern in an ordering.
def cumulative_coverage(detections, order):
    # Start with no faults observed before any patterns have been simulated.
    covered = set()
    # Include the zero-pattern point so curves start at the origin.
    counts = [0]
    # Visit candidate indices in exactly the requested order.
    for index in order:
        # Add only previously unseen faults to the accumulated set.
        covered.update(detections[index])
        # Record unique coverage rather than summing overlapping detection counts.
        counts.append(len(covered))
    # Return one count for every prefix, including the empty prefix.
    return counts


# Build an informed reference that greedily chooses the largest new fault contribution.
def greedy_order(detections):
    # Initially every candidate is still available, including duplicates and empty sets.
    remaining = set(range(len(detections)))
    # Keep the faults already covered by the chosen prefix.
    covered = set()
    # Record candidate indices in their selected order.
    order = []
    # Continue until all candidates have an ordering position.
    while remaining:
        # Prefer the largest new contribution and break ties using the smallest index.
        chosen = max(remaining, key=lambda index: (len(detections[index] - covered), -index))
        # Append the selected candidate even if it contributes no new faults.
        order.append(chosen)
        # Update the union of faults detected by the selected candidates.
        covered.update(detections[chosen])
        # Remove only the selected candidate index from consideration.
        remaining.remove(chosen)
    # Return the full permutation; this reference uses post-simulation knowledge.
    return order
