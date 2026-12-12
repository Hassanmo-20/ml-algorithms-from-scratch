"""Person 3 model definitions."""

from person3.models.cnn import MNISTCNN
from person3.models.feedforward import FeedforwardNN, count_trainable_parameters

__all__ = ["FeedforwardNN", "MNISTCNN", "count_trainable_parameters"]
