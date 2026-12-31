"""Select predictor positions for masked next-token policy loss.

This changes only lm_head positions. All input tokens still pass through the
transformer, including tool observations needed by later assistant tokens.
"""
import torch


def loss_token_positions(indices, seqlen, response_mask):
    """Return unpadded hidden-state indices predicting response_mask == 1.

    `indices` maps unpadded input positions into the padded [batch, seqlen]
    array. A hidden state at column c predicts the token at c+1, so the first
    response token uses the final prompt hidden state, not its own position.
    """
    if response_mask.ndim != 2 or response_mask.shape[1] == 0:
        raise ValueError("Expected nonempty [batch, response_length] mask")
    response_length = response_mask.shape[1]
    if seqlen <= response_length:
        raise ValueError("A prompt token is required to predict the first response")
    rows = torch.div(indices, seqlen, rounding_mode="floor")
    response_columns = indices.remainder(seqlen) + 1 - (seqlen - response_length)
    in_response = (response_columns >= 0) & (response_columns < response_length)
    active = response_mask[rows, response_columns.clamp(0, response_length - 1)].bool()
    selected = torch.nonzero(in_response & active, as_tuple=False).flatten()
    # Keep one graph-connected, masked-out predictor for an all-masked microbatch.
    # This avoids empty lm_head kernels / disconnected backward under FSDP. Its
    # value is multiplied by zero by the unchanged policy loss.
    if selected.numel() == 0:
        selected = torch.nonzero(in_response, as_tuple=False).flatten()[:1]
        if selected.numel() == 0:
            raise ValueError("No response predictor in an empty/prompt-only microbatch")
    return selected
