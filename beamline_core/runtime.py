"""Messages shared by calculation modules."""


class CalculationCancelled(RuntimeError):
    """Cooperative cancellation after saving exact point checkpoints."""
