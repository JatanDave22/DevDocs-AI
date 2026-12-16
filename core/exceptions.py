
class DevDocsError(Exception):
    """Base exception for DevDocs AI."""
    pass


class DocumentLoadError(DevDocsError):
    """Raised when a document cannot be loaded."""
    pass


class IndexingError(DevDocsError):
    """Raised when document indexing fails."""
    pass


class RetrievalError(DevDocsError):
    """Raised when document retrieval fails."""
    pass


class ConfigurationError(DevDocsError):
    """Raised when application configuration is invalid."""
    pass
