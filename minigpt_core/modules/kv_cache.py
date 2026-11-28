import torch


class StaticKVCache:
    """按 GQA 的 KV 头数预分配缓存。"""

    def __init__(
        self,
        max_batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype=torch.float32,
        device="cpu",
    ):
        self.max_seq_len = max_seq_len
        self.cache_k = torch.zeros(
            max_batch_size,
            n_kv_heads,
            max_seq_len,
            head_dim,
            dtype=dtype,
            device=device,
        )
        self.cache_v = torch.zeros(
            max_batch_size,
            n_kv_heads,
            max_seq_len,
            head_dim,
            dtype=dtype,
            device=device,
        )

    def update(
        self, k_val: torch.Tensor, v_val: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, seq_len, _ = k_val.shape
        end_pos = start_pos + seq_len
        assert end_pos <= self.max_seq_len
        self.cache_k[:batch_size, :, start_pos:end_pos, :] = k_val
        self.cache_v[:batch_size, :, start_pos:end_pos, :] = v_val
        return (
            self.cache_k[:batch_size, :, :end_pos, :],
            self.cache_v[:batch_size, :, :end_pos, :],
        )

    def memory_bytes(self) -> int:
        return 2 * self.cache_k.numel() * self.cache_k.element_size()
