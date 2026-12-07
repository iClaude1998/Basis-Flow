"""State-space losses of the four-anchor stage (4-NFE student only)."""
from __future__ import annotations


def endpoint_loss(x_hat_end, x_end_teacher, e4):
    """L_end = mean_d ( S(sg(x_j); t_j -> 0) - x_end_teacher )^2 / E4        -> [n]

    Corrects the endpoint read from a student roll-out anchor towards the paired teacher endpoint.
    Deliberately in state space and not divided by t_j^2: comparing mean velocities instead would
    amplify the small-t anchors.  E4 is the frozen energy of the fifth equation of the interval design;
    it depends neither on the prediction nor on t_j."""
    n = x_hat_end.shape[0]
    return (x_hat_end.reshape(n, -1) - x_end_teacher.reshape(n, -1).detach()).pow(2).mean(dim=1) / e4


def isg_loss(x_pred, x_target):
    """Intra-segment guidance: L_ISG = mean_d ( x_pred - sg(x_target) )^2     -> [n]

    x_pred   = S(x_t; t -> r), the student's direct advance over one segment (carries the gradient);
    x_target = one guided teacher Euler step x_t -> x_s, then the student from s to r (no gradient)."""
    n = x_pred.shape[0]
    return (x_pred.reshape(n, -1) - x_target.detach().reshape(n, -1)).pow(2).mean(dim=1)
