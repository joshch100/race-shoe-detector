"""Race shoe detector: find runners' shoes in race video and name the brand."""

__version__ = "0.0.1"
__all__ = ["Shoe", "ShoeDetector", "__version__"]


def __getattr__(name):
    # Lazy, so `python -m shoedet.predict` doesn't import predict twice.
    if name in ("Shoe", "ShoeDetector"):
        from . import predict

        return getattr(predict, name)
    raise AttributeError(name)
