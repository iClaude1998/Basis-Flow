"""The endpoint loss, which trains the 4-NFE student at the states of its own roll-out."""


def endpoint_loss(x, x_end, energy):
    """Distance of the endpoint x that the student reads out at a sampling anchor to the teacher's x_end.  -> [n]

    It is measured between states: a distance of mean velocities would weigh anchors close to the data more.  ``energy``
    is that of the fifth equation of the interval design."""
    return (x - x_end).flatten(1).pow(2).mean(1) / energy
