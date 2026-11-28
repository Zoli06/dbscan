from collections import deque

import numpy as np


def get_neighbors(points, point_index, eps):
    # distance from the chosen point to ALL points at once
    distances = np.sqrt(((points - points[point_index]) ** 2).sum(axis=1))

    # indices of the points that are close enough (the point itself included)
    return np.flatnonzero(distances <= eps).tolist()


def dbscan(points, eps, min_samples):
    points = np.asarray(points, dtype=float)
    labels = [0] * len(points)

    # 0 = unvisited
    # -1 = noise
    # positive number = cluster ID

    cluster_id = 0

    for point_index in range(len(points)):

        # Skip points that were already processed
        if labels[point_index] != 0:
            continue

        neighbors = get_neighbors(
            points,
            point_index,
            eps
        )

        # Not enough neighbors: probably noise
        if len(neighbors) < min_samples:
            labels[point_index] = -1
            continue

        # We found a new cluster
        cluster_id += 1

        labels[point_index] = cluster_id

        # Start expanding the cluster
        queue = deque(neighbors)

        while queue:
            neighbor_index = queue.popleft()

            # A previously classified noise point
            # can become a border point
            if labels[neighbor_index] == -1:
                labels[neighbor_index] = cluster_id

            # Already visited: don't expand it again
            if labels[neighbor_index] != 0:
                continue

            labels[neighbor_index] = cluster_id

            neighbor_neighbors = get_neighbors(
                points,
                neighbor_index,
                eps
            )

            # Core points expand the cluster
            if len(neighbor_neighbors) >= min_samples:
                queue.extend(neighbor_neighbors)

    return labels
