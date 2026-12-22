
import hashlib
import json
from pathlib import Path

from config import DOCUMENT_REGISTRY_PATH


def calculate_document_hash(file_path):
    """Calculate the SHA-256 hash of an entire document."""

    file_path = Path(file_path)

    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def generate_document_id(file_path):
    """Generate a stable ID based on the document's file path."""

    file_path = Path(file_path).resolve()

    return hashlib.sha256(
        str(file_path).encode("utf-8")
    ).hexdigest()


def load_document_registry():
    """Load the document registry from JSON."""

    if not DOCUMENT_REGISTRY_PATH.exists():
        return {}

    with open(DOCUMENT_REGISTRY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def save_document_registry(registry):
    """Save document records to JSON."""

    DOCUMENT_REGISTRY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(DOCUMENT_REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)


def find_duplicate_document(document_hash, registry, current_id=None):
    """Find another registered document with identical content."""

    for document_id, details in registry.items():

        if document_id == current_id:
            continue

        if details.get("document_hash") == document_hash:
            return details.get("file_name", document_id)

    return None


def detect_document_status(file_path, registry):
    """Identify whether a document is new, unchanged, modified, or duplicate."""

    file_path = Path(file_path).resolve()

    filename = file_path.name
    document_id = generate_document_id(file_path)
    current_hash = calculate_document_hash(file_path)

    existing_document = registry.get(document_id)

    if existing_document:
        previous_hash = existing_document.get("document_hash")

        if previous_hash == current_hash:
            return {
                "status": "unchanged",
                "file_name": filename,
                "document_id": document_id,
                "document_hash": current_hash,
            }

    duplicate_of = find_duplicate_document(
        current_hash,
        registry,
        current_id=document_id,
    )

    if duplicate_of:
        return {
            "status": "duplicate",
            "file_name": filename,
            "document_id": document_id,
            "document_hash": current_hash,
            "duplicate_of": duplicate_of,
        }

    status = "modified" if existing_document else "new"

    return {
        "status": status,
        "file_name": filename,
        "document_id": document_id,
        "document_hash": current_hash,
    }


def delete_document_record(document_id, registry):
    """Remove a document's record from the registry."""

    if document_id not in registry:
        return False

    del registry[document_id]

    save_document_registry(registry)

    return True
