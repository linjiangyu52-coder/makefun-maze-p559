# Maze shortest path, density-switched:
#   no walls        -> Manhattan distance outright
#   under 30% walls -> A* with Manhattan heuristic (compass-guided);
#                      it also wins on pillar lattices and light clutter
#   corridor mazes  -> bidirectional Dijkstra over junction cells only,
#                      walking degree-2 corridor chains as weighted edges
#                      (picked by sampling: most open cells degree <= 2)
#   dense clutter   -> bidirectional level BFS, smaller frontier first
# The newline at each row end is itself a wall, so left/right moves can
# never wrap; one extra wall row above and below stops vertical escapes.
import os
from heapq import heappop, heappush

WALL = bytes(1 if i in (35, 10) else 0 for i in range(256))


def bidir_bfs(mask, stride, start, goal):
    # Signed distances: positive from S, negative from E, |d|-1 = steps.
    dist = [0] * len(mask)
    dist[start] = 1
    dist[goal] = -1
    front_a, front_b = [start], [goal]
    depth_a = depth_b = 0
    best = -1
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            depth_a += 1
            nxt, append = [], None
            append = nxt.append
            for pos in front_a:
                for nb in (pos - 1, pos + 1, pos - stride, pos + stride):
                    if mask[nb]:
                        continue
                    d = dist[nb]
                    if d == 0:
                        dist[nb] = depth_a + 1
                        append(nb)
                    elif d < 0:
                        cand = depth_a - d - 1
                        if best < 0 or cand < best:
                            best = cand
            front_a = nxt
        else:
            depth_b += 1
            nxt = []
            append = nxt.append
            for pos in front_b:
                for nb in (pos - 1, pos + 1, pos - stride, pos + stride):
                    if mask[nb]:
                        continue
                    d = dist[nb]
                    if d == 0:
                        dist[nb] = -depth_b - 1
                        append(nb)
                    elif d > 0:
                        cand = depth_b + d - 1
                        if best < 0 or cand < best:
                            best = cand
            front_b = nxt
        # An unmet path must cross both explored balls, so once the
        # best meeting fits inside the two depths it cannot be beaten.
        if 0 < best <= depth_a + depth_b + 1:
            return best
    return best


def junction_dijkstra(mask, stride, start, goal):
    # Nodes are S, E and every cell whose open degree is not 2.  An
    # edge is a walk along a degree-2 corridor to the next node; its
    # weight is the walk length.  Corridor interiors are never queued.
    dists = [[-1] * len(mask), [-1] * len(mask)]
    dists[0][start] = 0
    dists[1][goal] = 0
    heaps = [[(0, start)], [(0, goal)]]
    best = -1
    while heaps[0] and heaps[1]:
        if best >= 0 and heaps[0][0][0] + heaps[1][0][0] >= best:
            break
        side = 0 if len(heaps[0]) <= len(heaps[1]) else 1
        heap, dist, other = heaps[side], dists[side], dists[1 - side]
        d, pos = heappop(heap)
        if d != dist[pos]:
            continue
        for nb in (pos - 1, pos + 1, pos - stride, pos + stride):
            if mask[nb]:
                continue
            prev, cur, steps = pos, nb, 1
            while cur != start and cur != goal:
                # Count open neighbours other than where we came from:
                # exactly one means the corridor continues through cur.
                nxt = -1
                cand = cur - 1
                if cand != prev and not mask[cand]:
                    nxt = cand
                cand = cur + 1
                if cand != prev and not mask[cand]:
                    if nxt >= 0:
                        break
                    nxt = cand
                cand = cur - stride
                if cand != prev and not mask[cand]:
                    if nxt >= 0:
                        break
                    nxt = cand
                cand = cur + stride
                if cand != prev and not mask[cand]:
                    if nxt >= 0:
                        break  # junction (degree >= 3): stop here
                    nxt = cand
                if nxt < 0:  # dead end: stop here
                    break
                prev, cur, steps = cur, nxt, steps + 1
            nd = d + steps
            if other[cur] >= 0:
                cand = nd + other[cur]
                if best < 0 or cand < best:
                    best = cand
            if dist[cur] < 0 or nd < dist[cur]:
                dist[cur] = nd
                heappush(heap, (nd, cur))
    return best


def astar(mask, stride, start, goal):
    # First a short flood from E: if E is boxed in, answer -1 without
    # searching the whole open field; if it reaches S, that is exact.
    seen = bytearray(len(mask))
    seen[goal] = 1
    front, depth, budget = [goal], 0, 4000
    while front and budget > 0:
        depth += 1
        nxt = []
        for pos in front:
            for nb in (pos - 1, pos + 1, pos - stride, pos + stride):
                if not mask[nb] and not seen[nb]:
                    if nb == start:
                        return depth
                    seen[nb] = 1
                    nxt.append(nb)
        budget -= len(nxt)
        front = nxt
    if not front:
        return -1
    er, ec = divmod(goal, stride)
    sr, sc = divmod(start, stride)
    dist = [-1] * len(mask)
    dist[start] = 0
    heap = [(abs(sr - er) + abs(sc - ec), 0, start)]
    while heap:
        _, neg_g, pos = heappop(heap)
        g = -neg_g
        if g != dist[pos]:
            continue
        if pos == goal:
            return g
        r, c = divmod(pos, stride)
        ng = g + 1
        for nb, h in ((pos - 1, abs(r - er) + abs(c - 1 - ec)),
                      (pos + 1, abs(r - er) + abs(c + 1 - ec)),
                      (pos - stride, abs(r - 1 - er) + abs(c - ec)),
                      (pos + stride, abs(r + 1 - er) + abs(c - ec))):
            if not mask[nb] and (dist[nb] < 0 or ng < dist[nb]):
                dist[nb] = ng
                # Tie-break on larger g: among equal f, go deeper.
                heappush(heap, (ng + h, -ng, nb))
    return -1


def solve(maze):
    nl = maze.find(b"\n")
    stride = (len(maze) + 1) if nl < 0 else nl + 1
    grid = b"#" * stride + maze + b"\n" + b"#" * stride
    mask = grid.translate(WALL)
    start = grid.index(b"S")
    goal = grid.index(b"E")
    walls = maze.count(b"#")
    cells = len(maze) - maze.count(b"\n")
    if walls == 0:
        sr, sc = divmod(start, stride)
        er, ec = divmod(goal, stride)
        return abs(sr - er) + abs(sc - ec)
    density = walls / cells
    if density < 0.30:
        return astar(mask, stride, start, goal)
    # Dense: is it corridors (perfect maze, serpentine) or clutter?
    # Sample open cells; corridors are mostly degree <= 2, clutter is
    # not, and junction compression only pays off on corridors.
    step = max(1, len(mask) // 600)
    sampled = corridor = 0
    for i in range(stride + step // 2, len(mask) - stride, step):
        if mask[i]:
            continue
        sampled += 1
        degree = (not mask[i - 1]) + (not mask[i + 1]) \
            + (not mask[i - stride]) + (not mask[i + stride])
        if degree <= 2:
            corridor += 1
    if sampled and corridor >= 0.98 * sampled:
        return junction_dijkstra(mask, stride, start, goal)
    return bidir_bfs(mask, stride, start, goal)


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    name = [n for n in os.listdir(in_dir) if n.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = []
    for maze in data.split(b"\n\n"):
        maze = maze.strip(b"\n")
        if maze:
            answers.append(str(solve(maze)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
