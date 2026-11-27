"""Convert token-ID lists to fixed-width padded NumPy arrays."""

import numpy as np


def pad_sequences(
    sequences: list[list[int]],
    max_length: int,
    padding: str = "post",
    truncating: str = "post",
) -> np.ndarray:
    """Pad/truncate sequences with zero, returning an integer matrix."""
    if max_length <= 0:
        raise ValueError("max_length must be greater than zero")
    if padding not in {"pre", "post"} or truncating not in {"pre", "post"}:
        raise ValueError("padding and truncating must each be 'pre' or 'post'")
    output = np.zeros((len(sequences), max_length), dtype=np.int32)
    for row, sequence in enumerate(sequences):
        if len(sequence) > max_length:
            sequence = (
                sequence[-max_length:]
                if truncating == "pre"
                else sequence[:max_length]
            )
        if not sequence:
            continue
        if padding == "pre":
            output[row, -len(sequence):] = sequence
        else:
            output[row, :len(sequence)] = sequence
    return output
