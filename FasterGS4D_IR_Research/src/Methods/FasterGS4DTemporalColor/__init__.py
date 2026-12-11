"""Native FasterGS4D with a time-conditioned RGB diffuse coefficient."""
from .model import TemporalColorModel as MODEL
from .renderer import TemporalColorRenderer as RENDERER
from Methods.FasterGS4D.Trainer import FasterGS4DTrainer as TRAINING_INSTANCE
