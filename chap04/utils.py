import torch
from torch import nn


GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary Size
    "context_length": 1024, # Context Length
    "emb_dim": 768,         # Embedding Dimension
    "n_heads": 12,          # Number of Attention Head
    "n_layers": 12,         # Number of Layers
    "drop_rate": 0.1,       # Dropout Rate
    "qkv_bias": False       # Query-Key-Value bias
}

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (
            1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * 
            (x + 0.044715 * torch.pow(x, 3)))
        )

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4*emb_dim),
            GELU(),
            nn.Linear(4*emb_dim, emb_dim),
        )
    def forward(self, x):
        return self.layers(x)

class MultiHeadAttention(nn.Module):
    """Multi-head attention that computes all heads with batched tensors.

    The query, key, and value projections are computed once and then split
    into ``num_heads`` parts of size ``head_dim = d_out // num_heads``.

    Args:
        d_in: Size of each input embedding vector.
        d_out: Total output size of all heads together. Must be divisible by
            ``num_heads``.
        context_length: Maximum number of tokens; sets the mask size.
        dropout: Dropout probability applied to the attention weights.
        num_heads: Number of attention heads.
        qkv_bias: Whether the query, key, and value layers use a bias term.

    Attributes:
        d_out: Total output size.
        num_heads: Number of attention heads.
        head_dim: Size of the vectors inside one head.
        W_query: Linear layer that maps inputs to queries.
        W_key: Linear layer that maps inputs to keys.
        W_value: Linear layer that maps inputs to values.
        out_proj: Linear layer applied to the joined head outputs.
        dropout: Dropout layer applied to the attention weights.
        mask: Non-trainable buffer of shape ``(context_length, context_length)``
            with ones above the diagonal.

    Raises:
        AssertionError: If ``d_out`` is not divisible by ``num_heads``.
    """

    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must divisable by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        # Each head works on a slice of size d_out // num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        # Final linear layer that mixes the information of all heads
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                      diagonal=1)
        )

    def forward(self, x):
        """Compute multi-head context vectors for a batch of sequences.

        Args:
            x: Input embeddings of shape ``(batch, num_tokens, d_in)``.

        Returns:
            Context vectors of shape ``(batch, num_tokens, d_out)``.

        Notes:
            In the code as written, the result of ``masked_fill`` is not
            assigned back to ``attn_scores``. ``masked_fill`` is not in-place,
            so the causal mask has no effect on the weights computed here.
        """
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        
        # Split the last dimension into heads: (b, T, d_out) -> (b, T, h, head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Put the head dimension before the token dimension: (b, h, T, head_dim)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Scores for every head: (b, h, T, head_dim) @ (b, h, head_dim, T) -> (b, h, T, T)
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill(mask_bool, -torch.inf)
        
        # keys.shape[-1] is head_dim here, so the scores are scaled by sqrt(head_dim)
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        # Weighted values (b, h, T, head_dim) -> (b, T, h, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)
        # Merge the heads: (b, T, h, head_dim) -> (b, T, d_out)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )
        context_vec = self.out_proj(context_vec)
        return context_vec

class TransformerBlock(nn.Module): 
    def __init__(self, cfg): 
        super().__init__() 
        self.att = MultiHeadAttention( 
            d_in=cfg["emb_dim"], 
            d_out=cfg["emb_dim"], 
            context_length=cfg["context_length"], 
            num_heads=cfg["n_heads"], 
            dropout=cfg["drop_rate"], 
            qkv_bias=cfg["qkv_bias"] 
        ) 
        self.ff = FeedForward(cfg) 
        self.norm1 = LayerNorm(cfg["emb_dim"]) 
        self.norm2 = LayerNorm(cfg["emb_dim"]) 
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"]) 
        
    def forward(self, x): 
        shortcut = x 
        x = self.norm1(x) 
        x = self.att(x) 
        x = self.drop_shortcut(x) 
        x = x + shortcut 
        
        shortcut = x 
        x = self.norm2(x) 
        x = self.ff(x) 
        x = self.drop_shortcut(x) 
        x = x + shortcut 
        
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )

        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits