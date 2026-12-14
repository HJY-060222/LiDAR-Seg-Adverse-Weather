"""V6.2 inference: point pooling, fixed caps and controlled spillover."""

import torch

from evidence import CLASSES, SIDE_WIDTH, bounded_winners, scan_inputs, winners


def decisions(scores, base, allowed, point):
    """Use raw echoes only. The last two policies restore equal numbers per class.

    A candidate rejected by the fixed cap is restored if another occupied
    height range independently favors the candidate among our four classes.
    The matched control restores the same count by local score margin.
    """
    plain = winners(scores, allowed)
    cap = bounded_winners(scores, base, allowed)
    supported = cap.clone()
    matched = cap.clone()
    for c, label in enumerate(CLASSES[1:], start=1):
        candidates = (plain == label) & (cap == CLASSES[0]) & allowed[0]
        agrees = torch.zeros_like(candidates)
        for offset in (0, SIDE_WIDTH):
            prob = point[:, offset : offset + 4]
            # Ties and missing sides give no support.
            other = torch.cat((prob[:, :c], prob[:, c + 1 :]), dim=1)
            agrees |= (point[:, offset + 4] > 0) & (prob[:, c] > other.amax(1))
        restore = candidates & agrees
        supported[restore] = label
        gain = (scores[:, c] - scores[:, 0]).masked_fill(~candidates, -torch.inf)
        order = torch.argsort(gain, descending=True, stable=True)
        first = torch.arange(len(order), device=order.device) < restore.sum()
        matched[order[first]] = label
    return dict(point=plain, point_cap=cap, supported=supported, matched=matched)


@torch.inference_mode()
def predict_scan(model, head, x, xyz, mask):
    """One shared frozen forward and one head; no semantic labels at inference."""
    logits, d1 = model.forward_with_d1(x[None])
    inputs = scan_inputs(logits[0], d1[0], xyz, mask, with_control=True)
    scores = head(inputs["local"], inputs["point"], inputs["base"])
    choices = decisions(scores, inputs["base"], inputs["allowed"], inputs["point"])
    outputs = {}
    for name, values in choices.items():
        pred = logits[0].argmax(0)
        pred.flatten()[inputs["index"]] = values
        outputs[name] = pred
    return outputs
