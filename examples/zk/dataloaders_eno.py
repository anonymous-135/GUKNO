"""Random space-time points for ENO on Zakharov-Kuznetsov; see ``examples.utils.data``."""

from functools import partial

from examples.utils.data import point_loader

get_dataloaders = partial(point_loader, "zk")
