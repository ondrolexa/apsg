"""Small helpers shared by ``_axes.py`` and ``_stereogrid.py``.

Kept in their own module (rather than living in ``_axes.py``) so
``_stereogrid.py`` can use them without an import cycle (``_axes.py``
imports ``StereoGrid`` from ``_stereogrid.py``).
"""

import numpy as np


def _as_vectors(xyz):
    """Normalize array-like input (shape (3,) or (N, 3)) to a unit-vector
    (N, 3) array. Anything numpy can coerce with ``asarray`` works, which
    includes apsg's ``Vector3``/``Vector3Set`` (they implement
    ``__array__``) without this module depending on apsg."""
    v = np.atleast_2d(np.asarray(xyz, dtype=float))
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / norm


def _crosses_geodesic(p, q, a, b):
    """Boolean array telling which of the great-circle arcs ``a[i] -> b[i]``
    cross the (minor) great-circle arc ``p -> q``. All vectors are unit."""
    n1 = np.cross(p, q)
    n2 = np.cross(a, b)
    d = np.cross(n1, n2)  # direction of the two intersections of the great circles
    norm = np.linalg.norm(d, axis=1)
    ok = norm > 1e-12
    d = d / np.where(ok, norm, 1.0)[:, None]
    hit = np.zeros(len(a), dtype=bool)
    for sign in (1.0, -1.0):
        c = sign * d
        on_pq = (np.cross(p, c) @ n1 > 0) & (np.cross(c, q) @ n1 > 0)
        on_ab = (np.einsum("ij,ij->i", np.cross(a, c), n2) > 0) & (
            np.einsum("ij,ij->i", np.cross(c, b), n2) > 0
        )
        hit |= ok & on_pq & on_ab
    return hit


def _ring_contains(ring, point):
    """Whether ``point`` lies on the side of the closed great-circle ring that
    does not contain the zenith ``(0, 0, -1)``: the great-circle arc from
    ``point`` to the zenith crosses the ring an odd number of times."""
    zenith = np.array([0.0, 0.0, -1.0])
    point = _as_vectors(point)[0]
    ring_end = np.roll(ring, -1, axis=0)
    if point[2] > 0.9998:
        # near the nadir the arc to the zenith is almost 180 degrees and ill
        # defined: go there via a point on the horizon instead
        east = np.array([1.0, 0.0, 0.0])
        crossings = _crosses_geodesic(point, east, ring, ring_end).sum()
        crossings += _crosses_geodesic(east, zenith, ring, ring_end).sum()
    else:
        crossings = _crosses_geodesic(point, zenith, ring, ring_end).sum()
    return int(crossings) % 2 == 1


def _horizon_ring(step=1.0):
    """The primitive circle (``z = 0``) as an (N, 3) array of unit vectors, sampled
    every ``step`` degrees."""
    rim = np.radians(np.arange(0.0, 360.0, step))
    return np.column_stack([np.cos(rim), np.sin(rim), np.zeros_like(rim)])


def _signed_area(xy):
    """Shoelace signed area of the closed polygon ``xy`` (N, 2): positive when the
    vertices run counter-clockwise."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _horizon_crossings(v, edges):
    """Where the ring meets the horizon, for each edge in `edges`.

    Returns the crossing points and, for each, the azimuth (relative to the
    crossing) at which the ring leaves it into the visible hemisphere. The
    latter orders crossings that coincide (rings crossing exactly on the
    horizon).
    """
    n = len(v)
    nodes, lean = [], []
    for k, i in enumerate(edges):
        a, b = v[i], v[(i + 1) % n]
        t = a[2] / (a[2] - b[2])
        node = a + t * (b - a)
        node /= np.linalg.norm(node)
        nodes.append(node)

        is_entry = k % 2 == 0
        if is_entry:
            j, walk = (i + 1) % n, 1
        else:
            j, walk = i, -1
        for _ in range(n):  # first vertex clearly above the horizon
            if v[j, 2] >= 1e-6:
                break
            j = (j + walk) % n
        turn = np.arctan2(v[j, 1], v[j, 0]) - np.arctan2(node[1], node[0])
        lean.append((turn + np.pi) % (2 * np.pi) - np.pi)
    return np.array(nodes), lean


def _visible_runs(v, edges, nodes):
    """The visible pieces: entry node 2r, vertices, exit node 2r + 1."""
    n = len(v)
    runs = []
    for r in range(len(edges) // 2):
        entry_edge, exit_edge = edges[2 * r], edges[2 * r + 1]
        stop = exit_edge + 1
        if exit_edge < entry_edge:
            stop += n  # the run wraps around the end of the ring
        index = np.arange(entry_edge + 1, stop) % n
        runs.append(np.vstack([nodes[2 * r], v[index], nodes[2 * r + 1]]))
    return runs


def _inside_rim_arcs(v, phi, lean):
    """The arcs of the primitive circle lying inside the region.

    Arcs between neighbouring crossings alternate inside/outside (the region
    flips at every crossing, also across a zero-width gap between coincident
    ones). Returns ``partner[node]``, the node at the other end of its inside
    arc, and ``sweep[a, b]``, the signed azimuth span of the arc from a to b.
    """
    order = np.lexsort((lean, np.round(phi / 1e-9)))
    span = phi[order]
    width = np.append(np.diff(span), span[0] + 2 * np.pi - span[-1])
    widest = int(np.argmax(width))
    # only the widest arc gets the (numerically safe) point test
    middle = span[widest] + width[widest] / 2
    widest_inside = _ring_contains(v, [np.cos(middle), np.sin(middle), 1e-6])

    partner, sweep = {}, {}
    for k in range(len(order)):
        same_parity_as_widest = (k - widest) % 2 == 0
        if widest_inside == same_parity_as_widest:
            a, b = order[k], order[(k + 1) % len(order)]
            partner[a], partner[b] = b, a
            sweep[a, b], sweep[b, a] = width[k], -width[k]
    return partner, sweep


def _chain_loops(runs, phi, partner, sweep, step):
    """Join the visible runs by the inside rim arcs into closed loops."""

    def rim_arc(a, b):
        """Points on the primitive circle from node a to node b."""
        count = max(2, int(np.ceil(abs(sweep[a, b]) / np.radians(step))) + 1)
        angles = phi[a] + np.linspace(0.0, sweep[a, b], count)
        return np.column_stack([np.cos(angles), np.sin(angles), np.zeros(count)])

    n_nodes = len(phi)
    loops, seen = [], set()
    for start in range(n_nodes):
        if start in seen or start not in partner:
            continue
        loop, current = [], start
        for _ in range(n_nodes):  # bounded: a bad pairing must not hang
            seen.add(current)
            run = runs[current // 2]
            if current % 2 == 0:
                end = current + 1
            else:  # entered at the exit node, so walk the run backwards
                run = run[::-1]
                end = current - 1
            seen.add(end)
            loop.append(run)
            next_node = partner.get(end)
            if next_node is None:
                break
            loop.append(rim_arc(end, next_node))
            current = next_node
            if current == start:
                break
        loops.append(np.vstack(loop))
    return loops


def _clip_ring_to_hemisphere(ring, step=1.0):
    """Clip the region bounded by a closed ring of unit vectors to the visible
    hemisphere (``z >= 0``), for filling it in the projection.

    The region is the side of the ring not containing the zenith (the
    projection's singular point). Where the ring runs through the hidden
    hemisphere, its excursion is replaced by the stretch of the primitive
    circle (``z = 0``) that belongs to the region.

    Args:
        ring: (N, 3) vectors, densely sampled boundary, closed implicitly.
        step (float): sampling of the primitive circle in degrees.

    Returns:
        list of (M, 3) arrays: closed boundary loops of the visible region
        (empty if nothing of the region is visible).

    Algorithm:

    1. Find the ring edges that cross the horizon and their crossing points
       (nodes). Walking the ring, nodes alternate entry (hidden -> visible)
       and exit; the vertices between an entry and the next exit form a
       visible *run*.
    2. Sort the nodes by azimuth around the primitive circle. Neighbouring
       nodes are joined by *rim arcs*, which alternate between lying inside
       and outside the region, because the region boundary is crossed at
       every node. Only the widest rim arc is tested with ``_ring_contains``
       (the narrow ones can be numerically degenerate); the others follow by
       alternation. Coincident nodes (two rings crossing on the horizon, e.g.
       an exactly dip-slip fault) are ordered by ``lean``, the azimuth at
       which the ring leaves them into the visible hemisphere.
    3. Chain run -> inside rim arc -> run ... until the loop closes. Each
       closed chain is one loop of the clipped region.

    Sketch of one loop (net seen from above, ``o`` the primitive circle)::

              E ~~~~~~~~~~~~ X        ~ : visible run of the ring, E -> X
          o                      o
        o                          o  the loop returns from X to E along
          o                      o    the inside rim arc (the lower part
              o   o   o   o   o       of the primitive circle here)
    """
    v = _as_vectors(ring).copy()
    v[np.abs(v[:, 2]) < 1e-9, 2] = 0.0  # points on the horizon count as visible
    v = _as_vectors(v)
    visible = v[:, 2] >= 0
    if visible.all():
        return [v]
    if not visible.any():
        # the region is either the whole visible hemisphere or none of it
        if _ring_contains(v, [0.0, 0.0, 1.0]):
            return [_horizon_ring(step)]
        return []

    # 1. cut the ring where it crosses the horizon
    n = len(v)
    next_index = np.roll(np.arange(n), -1)
    edges = np.flatnonzero(visible != visible[next_index])
    # rotate so that the crossings start with an entry (hidden -> visible)
    if visible[edges[0]]:
        edges = np.roll(edges, -1)
    nodes, lean = _horizon_crossings(v, edges)
    runs = _visible_runs(v, edges, nodes)

    # 2. find which arcs of the primitive circle bound the region
    phi = np.arctan2(nodes[:, 1], nodes[:, 0])
    partner, sweep = _inside_rim_arcs(v, phi, lean)

    # 3. chain runs and inside rim arcs into closed loops
    return _chain_loops(runs, phi, partner, sweep, step)
