"""Map the three scorer views to the visual tokens produced by LingBot's VAE."""
import torch

from other_models_ikv.runtime.types import Region


class VideoLayout:
    def __init__(self, height, width, tshape):
        if min(height, width) < 1 or (tshape and (height % 2 or width % 2)):
            raise ValueError("T-layout requires even camera patch dimensions")
        def camera_grid(camera, h, w):
            return [[(camera, y/h, x/w, (y+1)/h, (x+1)/w) for x in range(w)] for y in range(h)]
        high = camera_grid(0, height, width)
        if tshape:
            left = camera_grid(1, height//2, width//2)
            right = camera_grid(2, height//2, width//2)
            rows = [a+b for a, b in zip(left, right)] + high
        else:
            rows = [a+b+c for a, b, c in zip(high, camera_grid(1,height,width),
                                               camera_grid(2,height,width))]
        self.cells = [cell for row in rows for cell in row]
        weights = torch.zeros(len(self.cells), 3, 8, 8)
        edges = torch.arange(9, dtype=torch.float64) / 8
        for i, (cam, y0, x0, y1, x1) in enumerate(self.cells):
            def overlap(lo, hi):
                return (edges[1:].clamp(max=hi) - edges[:-1].clamp(min=lo)).clamp_min(0) / (hi-lo)
            weights[i, cam] = overlap(y0,y1)[:,None] * overlap(x0,x1)[None,:]
        self.weights = weights.flatten(1)

    def project(self, scores):
        # Scorer service returns [frame,row,camera,column] in native N0 order.
        grids = torch.as_tensor(scores).float().reshape(-1,8,3,8).transpose(1,2)
        return (grids.flatten(1) @ self.weights.T).flatten()

    def score_patches(self, prefix, ids, score_cells):
        """Project only overlapping scorer cells onto the requested native patches."""
        native = torch.as_tensor(ids, dtype=torch.long)
        frames, slots = native // len(self.cells), native % len(self.cells)
        rows, cells = self.weights[slots].nonzero(as_tuple=True)
        addresses, inverse = (frames[rows] * 192 + cells).unique(return_inverse=True)
        logits = torch.as_tensor(score_cells(prefix, addresses.tolist()), dtype=torch.float32)
        values = torch.zeros(len(ids))
        return values.index_add_(0, rows, logits[inverse] * self.weights[slots[rows], cells])

    def regions(self, start, count):
        return [(Region(str(frame), sensor, tuple(box)),)
                for frame in range(start, start+count) for sensor, *box in self.cells]
