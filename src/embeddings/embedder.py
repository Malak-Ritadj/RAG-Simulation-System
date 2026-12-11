
from sentence_transformers import SentenceTransformer
import numpy as np


# Model configuration
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_embedding_model():
    """
    Load the pretrained Sentence Transformer model.
    """

    model = SentenceTransformer(MODEL_NAME)

    return model


def generate_embeddings(model, texts):
    """
    Convert a list of text chunks into numerical vectors.

    Parameters:
        model: Loaded Sentence Transformer model.
        texts: List of text strings.

    Returns:
        NumPy array containing embeddings.
    """

    if not texts:
        return np.empty((0, model.get_sentence_embedding_dimension()),
                        dtype=np.float32)

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32
    )

    return np.asarray(embeddings, dtype=np.float32)


def get_embedding_dimension(model):
    """
    Return the number of dimensions in each embedding.
    """

    return model.get_sentence_embedding_dimension()
