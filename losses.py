"""
Lovász-Softmax loss for multi-class semantic segmentation.

Direct convex surrogate for the Jaccard index (IoU). Reference:
Berman et al., "The Lovasz-Softmax loss: A tractable surrogate for the
optimization of the intersection-over-union measure in neural networks",
CVPR 2018.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    """Compute gradient of Lovász extension w.r.t. sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union        = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard      = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_flat(probas, labels, classes="present"):
    """
    Multi-class Lovász-Softmax on flattened tensors.
      probas: (N, C) softmax probabilities  (float32 recommended)
      labels: (N,)   ground truth class indices
      classes: 'all' | 'present' | list of class indices
    """
    if probas.numel() == 0:
        return probas * 0.0

    C = probas.shape[1]

    if classes == "all":
        class_list = list(range(C))
    elif classes == "present":
        class_list = torch.unique(labels).tolist()
    else:
        class_list = list(classes)

    losses = []
    for c in class_list:
        fg = (labels == c).float()
        if fg.sum() == 0:
            continue
        class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm.data]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))

    if not losses:
        return probas.sum() * 0.0   # zero loss but with grad path

    return sum(losses) / len(losses)


class LovaszSoftmaxLoss(nn.Module):
    """
    Apply Lovász-Softmax to 2D segmentation logits.
      logits:  (B, C, H, W)
      targets: (B, H, W)  long
    """
    def __init__(self, ignore_index=None, classes="present"):
        super().__init__()
        self.ignore_index = ignore_index
        self.classes = classes

    def forward(self, logits, targets):
        probas = F.softmax(logits, dim=1)
        B, C, H, W = probas.shape
        probas_flat  = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
        targets_flat = targets.contiguous().view(-1)

        if self.ignore_index is not None:
            valid = targets_flat != self.ignore_index
            probas_flat  = probas_flat[valid]
            targets_flat = targets_flat[valid]

        return lovasz_softmax_flat(probas_flat, targets_flat, classes=self.classes)
