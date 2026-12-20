from .ordcon_loss import OrdConLoss
from .order_loss import OrderLearningLoss
from .soft_proxy_loss import SoftProxyMatchingLoss

__all__ = [
    "OrderLearningLoss",
    "SoftProxyMatchingLoss",
    "OrdConLoss",
]
