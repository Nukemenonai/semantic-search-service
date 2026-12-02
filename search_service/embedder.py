"""Text to unit vectors with sentence-transformers. Given: do not edit.

This is the model of the embeddings project (0x05): all-MiniLM-L6-v2, 384
dimensions. It needs the packages in requirements.txt and downloads the model
once. encode() returns a float32 array of shape (len(texts), 384) with rows of
L2 norm 1.0, so the inner product of two rows is their cosine similarity.
"""
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384
_model = None


def encode(texts):
    """Return the unit-length embeddings of texts, shape (len(texts), 384)."""
    global _model
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype=np.float32)
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    vectors = _model.encode(list(texts), normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)
