"""Per-image context bias estimates. No labels, learned parameters or dataset state."""
import numpy as np


def control_differences(left, right, min_controls=8):
    """Signed score shifts on reliable negative controls. Inputs are [points, queries].

    Use stable winners in the upper half of the joint margin distribution.
    A query cannot be its own control or the runner-up in either view.
    Center each vector to discard shifts that leave softmax unchanged.
    """
    channels = left.shape[1]
    empty = np.zeros(channels, dtype=np.float32)
    if len(left) < min_controls or channels < 3:
        return empty, empty

    def ranks(z):
        pair = np.argpartition(z, -2, axis=1)[:, -2:]
        scores = np.take_along_axis(z, pair, axis=1)
        return pair, scores[:, 1] - scores[:, 0]

    a, ma = ranks(left)
    b, mb = ranks(right)
    margin = np.minimum(ma, mb)
    stable = (a[:, 1] == b[:, 1]) & (margin > 0)
    if stable.sum() < min_controls:
        return empty, empty
    reliable = stable & (margin >= np.median(margin[stable]))
    controls = np.broadcast_to(reliable[:, None], left.shape).copy()
    np.put_along_axis(controls, a, False, axis=1)
    np.put_along_axis(controls, b, False, axis=1)
    counts = controls.sum(axis=0)
    valid = counts >= min_controls
    delta = left - right
    delta -= delta.mean(axis=1, keepdims=True)
    shifts = empty.copy()
    if valid.any():
        shifts[valid] = np.nanmedian(np.where(controls[:, valid], delta[:, valid], np.nan), axis=0)
    return shifts, np.where(valid, counts, 0)


def relative_biases(windows):
    """Solve b_i - b_j = median shift on each overlap, weighted by control count.

    Each entry is (grid_y, grid_x, scores[height,width,queries]) on the same
    image-aligned lattice. The minimum-norm solution has zero mean in each
    connected component. Isolated crops and unsupported queries stay at zero.
    """
    n = len(windows)
    channels = windows[0][2].shape[-1]
    laplacian = np.zeros((channels, n, n), dtype=np.float64)
    rhs = np.zeros((channels, n), dtype=np.float64)
    for i, (yi, xi, a) in enumerate(windows):
        for j in range(i):
            yj, xj, b = windows[j]
            y, x = max(yi, yj), max(xi, xj)
            h = min(yi + a.shape[0], yj + b.shape[0]) - y
            w = min(xi + a.shape[1], xj + b.shape[1]) - x
            if h <= 0 or w <= 0:
                continue
            left = a[y-yi:y-yi+h, x-xi:x-xi+w].reshape(-1, channels)
            right = b[y-yj:y-yj+h, x-xj:x-xj+w].reshape(-1, channels)
            shift, weight = control_differences(left, right)
            laplacian[:, i, i] += weight
            laplacian[:, j, j] += weight
            laplacian[:, i, j] -= weight
            laplacian[:, j, i] -= weight
            rhs[:, i] += weight * shift
            rhs[:, j] -= weight * shift
    inverse = np.linalg.pinv(laplacian, hermitian=True, rcond=1e-10)
    return (inverse @ rhs[..., None])[..., 0].T.astype(np.float32)


def correct_overlaps(logits, count, windows, strength):
    """Subtract estimated positive excess before averaging, using the original crop counts."""
    import torch

    if len(windows) < 2 or strength == 0:
        return logits
    # Sample the same image coordinates even when the last crop is off the ViT grid.
    # Pack all samples into a single host transfer for the small graph solve.
    sizes = [v.shape[-2:] for _, _, v in windows]
    packed = torch.cat([v.flatten(2) for _, _, v in windows], dim=2)
    samples = packed.transpose(1, 2).detach().float().cpu().numpy()
    offsets = np.cumsum([0] + [h*w for h, w in sizes])

    def solve(image):
        grid = [((y.start + 7) // 16, (x.start + 7) // 16, image[offsets[i]:offsets[i+1]].reshape(*sizes[i], logits.shape[1]))
                for i, (y, x, _) in enumerate(windows)]
        return relative_biases(grid)

    biases = logits.new_tensor(np.stack([solve(image) for image in samples])).clamp_min_(0)
    for i, (y, x, _) in enumerate(windows):
        # Each window contributes once to the original sum.
        logits[:, :, y, x] -= strength * biases[:, i, :, None, None] / count[:, :, y, x]
    return logits
