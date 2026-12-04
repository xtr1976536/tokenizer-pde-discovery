"""Encoder-decoder Transformer for trajectory-conditioned symbolic regression."""
import torch
from torch import nn
from torch.nn import functional as F
from math_tokenizer.eqgpt.author import definitions, namespace

TRAJECTORY_ARCHITECTURE = 'transformer-encoder-decoder-v1'


class UNet1d(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(channels, width, 3, padding=1), nn.GELU(),
                                   nn.Conv1d(width, width, 3, padding=1), nn.GELU())
        self.low = nn.Sequential(nn.Conv1d(width, 2 * width, 3, padding=1), nn.GELU(),
                                 nn.Conv1d(2 * width, width, 3, padding=1), nn.GELU())
        self.fuse = nn.Conv1d(2 * width, width, 3, padding=1)

    def forward(self, values):
        local = self.local(values)
        low = self.low(F.avg_pool1d(local, 2))
        up = F.interpolate(low, size=local.size(-1), mode='linear', align_corners=False)
        return self.fuse(torch.cat([local, up], dim=1))


class FourierBlock(nn.Module):
    def __init__(self, width, modes=16):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(width, width, modes, 2) / width)
        self.local = nn.Conv1d(width, width, 1)

    def forward(self, values):
        spectrum = torch.fft.rfft(values, dim=-1, norm='ortho')
        modes = min(spectrum.shape[-1], self.kernel.shape[-2])
        kernel = torch.view_as_complex(self.kernel[:, :, :modes].contiguous())
        band = torch.einsum('bim,iom->bom', spectrum[:, :, :modes], kernel)
        full = F.pad(band, (0, spectrum.shape[-1] - modes))
        return F.gelu(self.local(values) + torch.fft.irfft(full, n=values.shape[-1], norm='ortho'))


class FNO1d(nn.Sequential):
    def __init__(self, channels, width):
        super().__init__(nn.Conv1d(channels, width, 1),
                         FourierBlock(width), FourierBlock(width), FourierBlock(width))


class EquationModel(nn.Module):
    def __init__(self, width, layers, positions, vocabulary, backbone=None, frames=20, trajectory_features=False):
        super().__init__()
        heads = 8 if width >= 128 else 4
        self.head_count = heads
        head_width = 64 if width >= 128 else width // heads
        environment = namespace(vocab_size=vocabulary, max_pos=positions, n_layers=layers,
                                d_model=width, d_ff=2048 if width >= 128 else 4 * width,
                                d_k=head_width, d_v=head_width, n_heads=heads)
        self.core = definitions('gpt_model.py', environment)['GPT']()
        if backbone:
            spatial_width = min(width, 64)
            channels = 4 * frames + 7 if trajectory_features else frames + 5
            self.encoder = {'unet': UNet1d, 'fno': FNO1d}[backbone](channels, spatial_width)
            encoder_layer = nn.TransformerEncoderLayer(
                width, heads, 2 * width, dropout=0.0, activation='gelu', batch_first=True
            )
            self.conditioning = nn.ModuleDict(dict(
                projection=nn.Linear(spatial_width, width),
                trajectory_encoder=nn.TransformerEncoder(encoder_layer, num_layers=2),
                cross=nn.ModuleList(nn.MultiheadAttention(width, heads, batch_first=True)
                                    for _ in range(layers)),
                norm=nn.ModuleList(nn.LayerNorm(width) for _ in range(layers)),
            ))
            self.coefficients = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def encode(self, inputs):
        features = self.encoder(inputs).transpose(1, 2)
        projected = self.conditioning['projection'](features)
        return self.conditioning['trajectory_encoder'](projected)

    @staticmethod
    def heads(values, count):
        return values.unflatten(-1, (count, -1)).transpose(1, 2)

    def decode(self, tokens, memory=None, *, right_padded=False):
        decoder = self.core.decoder
        positions = torch.arange(tokens.size(1), device=tokens.device)
        hidden = decoder.tgt_emb(tokens) + decoder.pos_emb(positions)
        mask = None
        if not right_padded:
            causal = torch.ones(tokens.size(1), tokens.size(1), device=tokens.device, dtype=torch.bool).tril()
            mask = causal & tokens.ne(0)[:, None, None, :]
        for index, layer in enumerate(decoder.layers):
            attention = layer.dec_self_attn
            heads = self.head_count
            q = self.heads(attention.W_Q(hidden), heads)
            k = self.heads(attention.W_K(hidden), heads)
            v = self.heads(attention.W_V(hidden), heads)
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=right_padded)
            hidden = attention.layernorm(hidden + attention.fc(context.transpose(1, 2).flatten(2)))
            if memory is not None:
                cross_attention = self.conditioning['cross'][index]
                conditioned, _ = cross_attention(hidden, memory, memory, need_weights=False)
                hidden = self.conditioning['norm'][index](hidden + conditioned)
            hidden = layer.pos_ffn(hidden)
        return self.core.projection(hidden), hidden

    def generation_cache(self, count, length, memory=None):
        decoder = self.core.decoder
        layers = []
        for index, layer in enumerate(decoder.layers):
            attention = layer.dec_self_attn
            key = attention.W_K.weight.new_empty(count, self.head_count, length,
                                                  attention.W_K.out_features // self.head_count)
            value = attention.W_V.weight.new_empty(count, self.head_count, length,
                                                    attention.W_V.out_features // self.head_count)
            cross_kv = None
            if memory is not None:
                cross = self.conditioning['cross'][index]
                width = cross.embed_dim
                k, v = F.linear(memory, cross.in_proj_weight[width:], cross.in_proj_bias[width:]).chunk(2, dim=-1)
                cross_kv = (self.heads(k, cross.num_heads), self.heads(v, cross.num_heads))
            layers.append((key, value, cross_kv))
        mask = torch.empty((count, 1, 1, length), dtype=torch.bool, device=decoder.tgt_emb.weight.device)
        return layers, mask

    def decode_step(self, token, position, cache):
        decoder = self.core.decoder
        hidden = decoder.tgt_emb(token) + decoder.pos_emb.weight[position]
        layers, mask = cache
        end = position + 1
        mask[..., position] = token.ne(0).reshape(-1, 1, 1)
        for index, (layer, (key, value, cross_kv)) in enumerate(zip(decoder.layers, layers, strict=True)):
            attention = layer.dec_self_attn
            q = self.heads(attention.W_Q(hidden), self.head_count)
            key[:, :, position:end] = self.heads(attention.W_K(hidden), self.head_count)
            value[:, :, position:end] = self.heads(attention.W_V(hidden), self.head_count)
            context = F.scaled_dot_product_attention(q, key[:, :, :end], value[:, :, :end],
                                                     attn_mask=mask[..., :end])
            hidden = attention.layernorm(hidden + attention.fc(context.transpose(1, 2).flatten(2)))
            if cross_kv is not None:
                cross = self.conditioning['cross'][index]
                width = cross.embed_dim
                q = F.linear(hidden, cross.in_proj_weight[:width], cross.in_proj_bias[:width])
                context = F.scaled_dot_product_attention(self.heads(q, cross.num_heads), *cross_kv)
                conditioned = cross.out_proj(context.transpose(1, 2).flatten(2))
                hidden = self.conditioning['norm'][index](hidden + conditioned)
            hidden = layer.pos_ffn(hidden)
        return self.core.projection(hidden[:, 0])

    def predict_coefficients(self, hidden, sequence, memory, term_tokens):
        mask = sequence.ne(0).unsqueeze(-1)
        summary = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        term_mask = term_tokens.ne(0).unsqueeze(-1)
        term_embedding = (self.core.decoder.tgt_emb(term_tokens) * term_mask).sum(dim=2) / term_mask.sum(dim=2).clamp_min(1)
        count = term_tokens.size(1)
        trajectory = memory.mean(dim=1)
        inputs = torch.cat([term_embedding, summary[:, None, :].expand(-1, count, -1),
                            trajectory[:, None, :].expand(-1, count, -1)], dim=-1)
        return self.coefficients(inputs).squeeze(-1)
