"""BindFormer 7.4. UNet1D retains the original checkpoint interface."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def crossentropy_cut(y_pred, y_true):
    # Flatten tensors
    y_pred = y_pred.view(-1)
    y_true = y_true.view(-1)

    # Mask: only include positions where y_true >= -0.5
    mask = y_true >= -0.5

    # Clamp predictions to avoid log(0)
    y_pred = torch.clamp(y_pred, min=1e-7, max=1 - 1e-7)

    # BCE loss manually
    loss = -(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred))

    # Apply mask
    loss = loss[mask]

    # Mean of masked loss
    return loss.mean()


class Conv1DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, padding=4):
        super(Conv1DBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels, num_filters, stride=2):
        super(Encoder, self).__init__()
        self.pool = nn.MaxPool1d(kernel_size=stride, stride=stride)
        self.block1 = Conv1DBlock(in_channels, num_filters)
        self.block2 = Conv1DBlock(num_filters, num_filters)

    def forward(self, x):
        x_pooled = self.pool(x)
        x = self.block1(x_pooled)
        x = self.block2(x)
        return x, x_pooled


class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super(Decoder, self).__init__()
        self.upsample = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=stride, stride=stride)
        self.conv1 = Conv1DBlock(out_channels + (out_channels + 1), out_channels)
        self.conv2 = Conv1DBlock(out_channels, out_channels)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat((x, skip), dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer Block for sequence processing."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, C, Seq) -> (B, Seq, C)
        attn_out, _ = self.attn(x, x, x)  # Self-attention
        x = self.norm1(x + attn_out)  # Add & Norm
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)  # Add & Norm
        x = x.permute(0, 2, 1)  # (B, Seq, C) -> (B, C, Seq)
        return x


def grow_sizes(in_ch: int, factor: float = 1.5, stages: int = 6):
    """Grow one channel count per encoder stage."""
    sizes = [in_ch]
    for _ in range(stages - 1):
        nxt = max(sizes[-1] + 1, int(round(sizes[-1] * factor)))
        sizes.append(nxt)
    return sizes


class UNet1D(nn.Module):
    """U-Net 1D with Dual-Branch Encoders (seq & feature) and late fusion + Transformer bottleneck."""

    def __init__(self, seq_in=4, feat_in=5, factor=1.5, num_heads=3, stages=6, out_channels=1):
        super().__init__()
        self.seq_in = seq_in
        self.feat_in = feat_in
        self.factor = factor
        self.num_heads = num_heads
        self.stages = stages

        seq_sizes = grow_sizes(self.seq_in, factor=factor, stages=stages)  # e.g. [5, 8, 12, 18, 27, 40]
        feat_sizes = grow_sizes(self.feat_in, factor=factor, stages=stages)  # e.g. [4, 6,  9, 14, 21, 32]

        final_ch = max(seq_sizes[-1], feat_sizes[-1])
        seq_sizes[-1] = final_ch
        feat_sizes[-1] = final_ch

        self.seq_sizes = seq_sizes
        self.feat_sizes = feat_sizes

        fused_C = final_ch * 2

        pad_ch = (num_heads - (fused_C % num_heads)) % num_heads

        self.pad_ch = pad_ch

        skip_chs = [self.seq_sizes[k] + self.feat_sizes[k] for k in range(len(self.seq_sizes))]
        dec_outs = [max(1, skip_chs[k] - 1) for k in range(len(skip_chs) - 2, -1, -1)]

        decoder_sizes = [fused_C] + dec_outs

        self.seq_initial = nn.Sequential(
            Conv1DBlock(self.seq_in, self.seq_sizes[0]),
            Conv1DBlock(self.seq_sizes[0], self.seq_sizes[0]),
        )
        self.feat_initial = nn.Sequential(
            Conv1DBlock(self.feat_in, self.feat_sizes[0]),
            Conv1DBlock(self.feat_sizes[0], self.feat_sizes[0]),
        )

        self.seq_encoders = nn.ModuleList(
            [
                Encoder(self.seq_sizes[0], self.seq_sizes[1], stride=2),
                Encoder(self.seq_sizes[1], self.seq_sizes[2], stride=2),
                Encoder(self.seq_sizes[2], self.seq_sizes[3], stride=2),
                Encoder(self.seq_sizes[3], self.seq_sizes[4], stride=5),
                Encoder(self.seq_sizes[4], self.seq_sizes[5], stride=5),
            ]
        )
        self.feat_encoders = nn.ModuleList(
            [
                Encoder(self.feat_sizes[0], self.feat_sizes[1], stride=2),
                Encoder(self.feat_sizes[1], self.feat_sizes[2], stride=2),
                Encoder(self.feat_sizes[2], self.feat_sizes[3], stride=2),
                Encoder(self.feat_sizes[3], self.feat_sizes[4], stride=5),
                Encoder(self.feat_sizes[4], self.feat_sizes[5], stride=5),
            ]
        )

        self.transformer = TransformerBlock(
            embed_dim=fused_C + pad_ch, num_heads=num_heads, ff_dim=(fused_C + pad_ch) * 2
        )

        self.bottleneck_conv = Conv1DBlock(fused_C, fused_C)

        self.decoders = nn.ModuleList(
            [
                Decoder(decoder_sizes[0], decoder_sizes[1], stride=5),
                Decoder(decoder_sizes[1], decoder_sizes[2], stride=5),
                Decoder(decoder_sizes[2], decoder_sizes[3], stride=2),
                Decoder(decoder_sizes[3], decoder_sizes[4], stride=2),
                Decoder(decoder_sizes[4], decoder_sizes[5], stride=2),
            ]
        )

        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=5)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=5)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv_trans = nn.Conv1d(decoder_sizes[5], 75, kernel_size=1)
        self.final_output = nn.Conv1d(75, out_channels, kernel_size=1)
        self.final_activation = nn.Sigmoid()

    def forward(self, x):
        """Map (batch, seq_in + feat_in, 25600) to (batch, 1, 128)."""

        x_seq = x[:, : self.seq_in, :]
        x_feat = x[:, self.seq_in :, :]

        seq_skips = []
        feat_skips = []

        x_seq = self.seq_initial(x_seq)
        x_feat = self.feat_initial(x_feat)
        seq_skips.append(x_seq)
        feat_skips.append(x_feat)

        for enc in self.seq_encoders:
            x_seq, x_seq_pooled = enc(x_seq)
            seq_skips.append(x_seq)

        for enc in self.feat_encoders:
            x_feat, x_feat_pooled = enc(x_feat)
            feat_skips.append(x_feat)

        x_fused = torch.cat([x_seq, x_feat], dim=1)

        combined_skips = [torch.cat([s, f], dim=1) for s, f in zip(seq_skips, feat_skips)]

        # x_fused: (B, fused_C, L)

        if self.pad_ch > 0:
            x_pad = F.pad(x_fused, (0, 0, 0, self.pad_ch), mode="constant", value=0)

            x_trans = self.transformer(x_pad)

            x_after = x_trans[:, : -self.pad_ch, :]
        else:
            x_trans = self.transformer(x_fused)  # (B, fused_C, L)
            x_after = x_trans

        x_bottleneck = self.bottleneck_conv(x_after)

        x_up = x_bottleneck
        for i, dec in enumerate(self.decoders):
            x_up = dec(x_up, combined_skips[-(i + 2)])

        x_out = self.pool1(x_up)
        x_out = self.conv_trans(x_out)
        x_out = self.pool2(x_out)
        x_out = self.pool3(x_out)
        x_out = self.pool4(x_out)
        x_out = self.pool5(x_out)

        x_out = self.final_output(x_out)
        x_out = self.final_activation(x_out)
        return x_out
