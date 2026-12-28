class InvalidImageError(ValueError):
    """The uploaded bytes are not an image we can read."""


class ModelNotReadyError(RuntimeError):
    """No usable model is loaded."""


class UnknownModelError(LookupError):
    """The caller asked for a model we do not have."""


class ServiceBusyError(RuntimeError):
    """Too many predictions are already waiting."""
