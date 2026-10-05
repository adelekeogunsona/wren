"""Transformer over the 64 squares with a policy head and a value head."""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from wren.encode import NO_EP, NUM_MOVES


@dataclass
class Config:
    dim: int = 256
    layers: int = 8
    heads: int = 8
    ffn: int = 512


def underpromotion_squares() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From square, to square and piece for each of the 72 underpromotion slots.

    Slots for a file step off the board point at a real square; they never
    match a legal move, so the engine never reads them.
    """
    frm, to, piece = [], [], []
    for ff in range(8):
        for delta in (-1, 0, 1):
            tf = min(max(ff + delta, 0), 7)
            for p in range(3):
                frm.append(48 + ff)
                to.append(56 + tf)
                piece.append(p)
    return torch.tensor(frm), torch.tensor(to), torch.tensor(piece)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.ff1 = nn.Linear(cfg.dim, cfg.ffn)
        self.ff2 = nn.Linear(cfg.ffn, cfg.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


class Wren(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(13, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.ep = nn.Embedding(NO_EP + 1, d)
        self.castling = nn.Linear(4, d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.promo = nn.Linear(d, 3)
        self.value = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
        frm, to, piece = underpromotion_squares()
        self.register_buffer("up_from", frm, persistent=False)
        self.register_buffer("up_to", to, persistent=False)
        self.register_buffer("up_piece", piece, persistent=False)
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8]), persistent=False)

    def forward(self, pieces: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pieces (B, 64) int, meta (B, 2) int with castling bits and en passant square.

        Returns policy logits (B, NUM_MOVES) and a value logit (B,) for the side to move.
        """
        castling = ((meta[:, :1] & self.bits) > 0).to(self.square.dtype)
        x = self.piece(pieces.long()) + self.square + self.castling(castling)[:, None, :]
        ep = meta[:, 1].long()
        x = x + self.ep(ep)[:, None, :] * F.one_hot(ep, NO_EP + 1)[:, :64, None].to(x.dtype)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        attn = torch.einsum("bfd,btd->bft", self.query(x), self.key(x)) / self.cfg.dim**0.5
        under = attn[:, self.up_from, self.up_to] + self.promo(x)[:, self.up_to, self.up_piece]
        policy = torch.cat([attn.flatten(1), under], dim=1)
        value = self.value(x.mean(dim=1)).squeeze(-1)
        assert policy.shape[1] == NUM_MOVES
        return policy, value


def save(model: Wren, path: str) -> None:
    torch.save({"config": asdict(model.cfg), "state": model.state_dict()}, path)


def load(path: str, device: str = "cpu") -> Wren:
    ckpt = torch.load(path, map_location=device)
    model = Wren(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval()
