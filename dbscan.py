import math

import numpy as np

def distance(point_a, point_b):
    x1, y1 = point_a
    x2, y2 = point_b

    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

def get_neighbours(points, i, eps):
    neighbors = []
    for j in range(len(points)):
        if distance(points[i], points[j]) <= eps:
            neighbors.append(j)
    return neighbors

def dbscan(points, eps, min_samples):
    labels = [0] * len(points)

    cluster_id = 0

    for i in range(len(points)):
        if labels[i] != 0:
            continue

        neighbors = get_neighbours(points, i, eps)

        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        cluster_id += 1
        labels[i] = cluster_id

        queue = list(neighbors)
        while queue:
            neighbor_index = queue.pop(0)

            if labels[neighbor_index] == -1:
                labels[neighbor_index] = cluster_id
                continue

            if labels[neighbor_index] != 0:
                continue

            labels[neighbor_index] = cluster_id

            neighbor_neighbors = get_neighbours(points, neighbor_index, eps)

            if len(neighbor_neighbors) >= min_samples:
                queue.extend(neighbor_neighbors)

    return labels
