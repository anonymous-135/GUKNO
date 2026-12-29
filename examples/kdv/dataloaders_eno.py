"""Random space-time points for ENO on KdV; see ``examples.utils.data``."""

from functools import partial

from examples.utils.data import point_loader

get_dataloaders = partial(point_loader, "kdv")
