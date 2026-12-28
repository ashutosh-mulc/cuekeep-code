"""Not written yet: connect PagedVisualCache to Qwen3-VL's attention in Hugging Face transformers 5.x. This
belongs to the paging work, which was dropped (decisions/0009). The plan is kept for reference.

Plan
    1. Run the prefill with the normal cache. Then, for each paged layer, take out the image tokens, group
       them into regions with pooling.region_ids_for_spans, give them to PagedVisualCache.ingest and delete
       them from the normal cache.
    2. Replace the attention of each paged layer. At each decode step it computes the attention mass outside
       the image, lets the cache score regions and fetch, commits the fetches that are due, concatenates the
       text keys with the cache's attention inputs and runs attention with the added bias.
    3. Check: with room for every region, the output must match the full cache to bf16 precision.

Points to check on the server
    Keys are cached after position rotation, so pooled keys average rotated keys (research/open_questions.md,
    Q1). Qwen3-VL also adds image features to the hidden states of early layers (DeepStack), so record which
    layers are paged."""

from __future__ import annotations


def install_paged_attention(model, cache, cfg):  # pragma: no cover (server only)
    raise NotImplementedError("Write against the installed transformers 5.x on the GPU server; see module docstring.")
