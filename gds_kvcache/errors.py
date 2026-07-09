class GDSIOError(IOError):
    """Raised on cuFile / host I/O failures (short reads/writes, bad status)."""


class GDSManifestError(ValueError):
    """Raised when a non-empty manifest file fails to parse (genuinely corrupt)."""
