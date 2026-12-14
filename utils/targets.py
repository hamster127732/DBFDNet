import hashlib
import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.morphology import skeletonize

from Config import (
    ENDPOINT_RADIUS_SCALE,
    JUNCTION_RADIUS_SCALE,
    SMOOTH_RADIUS,
    TARGET_VERSION,
    WIDTH_THRESHOLD,
)
from utils.utils import atomic_save

NEIGHBORS = [(dy, dx, math.hypot(dy, dx))
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def build_skeleton_graph(skeleton):
    coords = np.argwhere(skeleton)
    index = np.full(skeleton.shape, -1, dtype=np.int32)
    index[skeleton] = np.arange(len(coords))
    graph = [[] for _ in coords]
    height, width = skeleton.shape
    for node, (y, x) in enumerate(coords):
        for dy, dx, step in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width) or not skeleton[ny, nx]:
                continue
            if dy and dx and (skeleton[y, nx] or skeleton[ny, x]):
                continue
            graph[node].append((int(index[ny, nx]), step))
    return coords, graph


def graph_influence(graph, sources, radii):
    remaining = np.full(len(graph), -np.inf)
    queue = []
    for node, radius in zip(sources, radii):
        remaining[node] = max(remaining[node], float(radius))
        heapq.heappush(queue, (-float(radius), int(node)))
    while queue:
        negative, node = heapq.heappop(queue)
        budget = -negative
        if budget < remaining[node] - 1e-10:
            continue
        for other, step in graph[node]:
            next_budget = budget - step
            if next_budget >= 0 and next_budget > remaining[other] + 1e-10:
                remaining[other] = next_budget
                heapq.heappush(queue, (-next_budget, other))
    return remaining >= 0


def graph_components(graph, allowed):
    seen = np.zeros(len(graph), dtype=bool)
    for root in np.flatnonzero(allowed):
        if seen[root]:
            continue
        component = []
        stack = [int(root)]
        seen[root] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for other, _ in graph[node]:
                if allowed[other] and not seen[other]:
                    seen[other] = True
                    stack.append(other)
        yield np.asarray(component, dtype=np.int32)


def smooth_on_branches(graph, raw_width, reliable, radius):
    result = raw_width.copy()
    if radius <= 0:
        return result
    for root in np.flatnonzero(reliable):
        queue = [(0.0, int(root))]
        distances = {int(root): 0.0}
        values = []
        while queue:
            distance, node = heapq.heappop(queue)
            if distance > distances[node] + 1e-10:
                continue
            values.append(raw_width[node])
            for other, step in graph[node]:
                candidate = distance + step
                if (reliable[other] and candidate <= radius
                        and candidate < distances.get(other, np.inf) - 1e-10):
                    distances[other] = candidate
                    heapq.heappush(queue, (candidate, other))
        result[root] = float(np.median(values))
    return result


def propagate_inside_mask(mask, seed_coords, seed_widths):
    height, width = mask.shape
    distances = np.full(mask.shape, np.inf)
    owners = np.full(mask.shape, -1, dtype=np.int32)
    queue = []
    for owner, (y, x) in enumerate(seed_coords):
        distances[y, x] = 0.0
        owners[y, x] = owner
        queue.append((0.0, owner, int(y), int(x)))
    heapq.heapify(queue)
    while queue:
        distance, owner, y, x = heapq.heappop(queue)
        if distance > distances[y, x] + 1e-10 or owner != owners[y, x]:
            continue
        for dy, dx, step in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width) or not mask[ny, nx]:
                continue
            candidate = distance + step
            better = candidate < distances[ny, nx] - 1e-10
            tied = abs(candidate - distances[ny, nx]) <= 1e-10
            if better or (tied and owner < owners[ny, nx]):
                distances[ny, nx] = candidate
                owners[ny, nx] = owner
                heapq.heappush(queue, (candidate, owner, ny, nx))
    if np.any(mask & (owners < 0)):
        raise RuntimeError("Some vessel pixels have no width estimate. Check the mask and centerline.")
    width_map = np.zeros(mask.shape, dtype=np.float32)
    width_map[mask] = seed_widths[owners[mask]]
    return width_map


def estimate_centerline_width(padded_mask, coordinates):
    nearest = distance_transform_edt(
        padded_mask, return_distances=False, return_indices=True,
    )
    points = coordinates.astype(np.float64) + 1.0
    rows, cols = points.astype(np.intp).T
    directions = nearest[:, rows, cols].T - points
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    mask_float = padded_mask.astype(np.float32)
    width = np.zeros(len(points), dtype=np.float64)
    step = 0.5
    for sign in (-1, 1):
        pending = np.arange(len(points))
        prev = np.ones(len(points), dtype=np.float32)
        distance = step
        while pending.size:
            positions = points[pending] + sign * distance * directions[pending]
            values = map_coordinates(
                mask_float, positions.T, order=1, mode="constant", cval=0.0,
                prefilter=False,
            )
            crossed = values <= 0.5
            previous = prev[pending[crossed]]
            width[pending[crossed]] += distance - step + step * (
                (previous - 0.5) / (previous - values[crossed])
            )
            pending = pending[~crossed]
            prev[pending] = values[~crossed]
            distance += step
    return width


def split_vessel_mask(mask, width_threshold=WIDTH_THRESHOLD,
                      smooth_radius=SMOOTH_RADIUS,
                      junction_scale=JUNCTION_RADIUS_SCALE,
                      endpoint_scale=ENDPOINT_RADIUS_SCALE):
    settings = (width_threshold, smooth_radius, junction_scale, endpoint_scale)
    if not all(math.isfinite(float(value)) for value in settings):
        raise ValueError("All parameters must be finite.")
    if width_threshold <= 0 or min(smooth_radius, junction_scale, endpoint_scale) < 0:
        raise ValueError("Width threshold must be positive and all radii and scales must be nonnegative.")
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a nonempty two-dimensional binary mask.")
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, np.uint8), np.zeros(mask.shape, np.uint8)

    padded = np.pad(mask, 1, constant_values=False)
    skeleton = skeletonize(padded)[1:-1, 1:-1]
    coords, graph = build_skeleton_graph(skeleton)
    raw_width = estimate_centerline_width(padded, coords)
    degree = np.asarray([len(edges) for edges in graph])

    junctions = np.flatnonzero(degree >= 3)
    junction_zone = graph_influence(
        graph, junctions, junction_scale * raw_width[junctions] / 2.0)
    endpoints = np.flatnonzero(degree <= 1)
    endpoint_zone = graph_influence(
        graph, endpoints, endpoint_scale * raw_width[endpoints] / 2.0)
    reliable = ~(junction_zone | endpoint_zone)
    smoothed = smooth_on_branches(graph, raw_width, reliable, smooth_radius)
    seeds = reliable.copy()

    for segment in graph_components(graph, ~junction_zone):
        if not seeds[segment].any():
            smoothed[segment] = np.median(raw_width[segment])
            seeds[segment] = True

    for component in graph_components(graph, np.ones(len(graph), dtype=bool)):
        if not seeds[component].any():
            smoothed[component] = np.median(raw_width[component])
            seeds[component] = True

    width_map = propagate_inside_mask(mask, coords[seeds], smoothed[seeds])
    fine = mask & (width_map <= width_threshold)
    coarse = mask & ~fine
    return coarse.astype(np.uint8), fine.astype(np.uint8)


def make_branch_targets(mask):
    thick, thin = split_vessel_mask(mask)

    thick_centerline = skeletonize(mask.astype(bool)) & thick.astype(bool)
    return thick, thin | thick_centerline.astype(np.uint8)


def cached_branch_targets(mask, cache_dir):
    settings = (TARGET_VERSION, mask.shape,
                WIDTH_THRESHOLD, SMOOTH_RADIUS, JUNCTION_RADIUS_SCALE,
                ENDPOINT_RADIUS_SCALE)
    digest = hashlib.sha256(repr(settings).encode())
    digest.update(mask.tobytes())
    path = cache_dir / f"{digest.hexdigest()}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                thick, thin = saved["thick"], saved["thin"]
            if thick.shape == thin.shape == mask.shape and np.array_equal(thick | thin, mask):
                return thick, thin
        except (OSError, ValueError, KeyError, EOFError):
            pass
    thick, thin = make_branch_targets(mask)
    atomic_save(path, lambda stream: np.savez_compressed(stream, thick=thick, thin=thin))
    return thick, thin
