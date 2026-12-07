import math

import torch
from einops import rearrange
from torch import Tensor, nn

from data.actions import ActionTensors
from ml_utils.utils import init_weights
from world_model.utils import symlog_normalize


class ActionEncoder(torch.nn.Module):
    """Mouse and keyboard actions to one conditioning vector per latent frame, the
    `temporal_downsampling` steps a latent covers pooled into it; whole-row action dropout
    (mouse and keyboard independently) during training."""

    def __init__(
        self,
        num_key_presses: int,
        dim: int,
        temporal_downsampling: int,
        dropout_prob: float = 0.0,
        max_mouse_movement: int = 2048,
        learned_temporal_pool: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.temporal_downsampling = temporal_downsampling
        self.dropout_prob = dropout_prob
        self.max_mouse_movement = max_mouse_movement

        mouse_dim = dim // 2
        keyboard_dim = dim - mouse_dim
        self.mouse_mlp = nn.Linear(2, mouse_dim)
        self.mouse_sensitivity_mlp = nn.Linear(1, mouse_dim)
        self.mouse_sensitivity_dropout_token = nn.Parameter(0.02 * torch.randn(1, 1, mouse_dim))

        # closest power of 2
        keyboard_split_dim = 2 ** math.floor(math.log2(keyboard_dim / num_key_presses))
        keyboard_remaining_dim = keyboard_dim - num_key_presses * keyboard_split_dim

        if keyboard_remaining_dim > 0:
            self.register_buffer(
                "keyboard_zero_vector",
                torch.zeros((1, 1, keyboard_remaining_dim)),
                persistent=False,
            )
        else:
            self.keyboard_zero_vector = None

        self.keyboard_embedding_dict = nn.ModuleDict()
        for k in range(num_key_presses):
            self.keyboard_embedding_dict[str(k)] = nn.Embedding(2, keyboard_split_dim)

        self.keyboard_mlp = nn.Linear(keyboard_dim, keyboard_dim)

        self.learned_temporal_pool = learned_temporal_pool
        if learned_temporal_pool:
            self.mouse_temporal_pool = nn.Linear(temporal_downsampling * mouse_dim, mouse_dim)
            self.keyboard_temporal_pool = nn.Linear(
                temporal_downsampling * keyboard_dim, keyboard_dim
            )

        self.joint_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.mouse_dropout_token, self.keyboard_dropout_token = None, None
        if dropout_prob > 0:
            self.mouse_dropout_token = nn.Parameter(0.02 * torch.randn(1, 1, mouse_dim))
            self.keyboard_dropout_token = nn.Parameter(0.02 * torch.randn(1, 1, keyboard_dim))

        # initial action token
        self.initial_action_token = nn.Parameter(0.02 * torch.randn(1, 1, dim))

        self.apply(init_weights)

    def forward(self, actions: ActionTensors) -> Tensor:
        mouse_movements = actions.mouse_movements
        batch_size, n_actions, _ = mouse_movements.shape
        device = mouse_movements.device

        # we record raw mouse deltas Δx and Δy, their unit is in dots through the formula
        # Δx = physical_mouse_displacement_in_inches * DPI , where DPI is mouse-dependent.
        # This translates to an in-game movement (Δx, Δy) * game_mouse_sensitivity
        mouse_movements = mouse_movements.clamp(-self.max_mouse_movement, self.max_mouse_movement)
        delta_xy_normalized = symlog_normalize(
            mouse_movements, scale=1.0, max_value=self.max_mouse_movement
        )
        mouse_embed = self.mouse_mlp(delta_xy_normalized)

        # mouse sensitivity
        mouse_sensitivity = rearrange(actions.game_mouse_sensitivity, "b -> b 1 1")
        mouse_sensitivity_mask = torch.isnan(mouse_sensitivity)
        mouse_sensitivity = torch.nan_to_num(mouse_sensitivity, nan=1.0)
        mouse_sensitivity_embed = self.mouse_sensitivity_mlp(mouse_sensitivity)
        mouse_sensitivity_embed = torch.where(
            mouse_sensitivity_mask, self.mouse_sensitivity_dropout_token, mouse_sensitivity_embed
        )

        mouse_embed = mouse_embed + mouse_sensitivity_embed

        key_presses = actions.key_presses
        keyboard_embed_list = [
            self.keyboard_embedding_dict[str(k)](key_presses[:, :, k])
            for k in range(key_presses.shape[-1])
        ]

        if self.keyboard_zero_vector is not None:
            keyboard_embed_list.append(self.keyboard_zero_vector.expand(batch_size, n_actions, -1))

        keyboard_embed = torch.cat(keyboard_embed_list, dim=-1)
        keyboard_embed = self.keyboard_mlp(keyboard_embed)

        # Temporally downsample
        mouse_embed = mouse_embed.unflatten(dim=1, sizes=(-1, self.temporal_downsampling))
        keyboard_embed = keyboard_embed.unflatten(dim=1, sizes=(-1, self.temporal_downsampling))
        if self.learned_temporal_pool:
            mouse_embed = self.mouse_temporal_pool(mouse_embed.flatten(2))
            keyboard_embed = self.keyboard_temporal_pool(keyboard_embed.flatten(2))
        else:
            mouse_embed = mouse_embed.mean(dim=2)
            keyboard_embed = keyboard_embed.mean(dim=2)

        if self.training and self.dropout_prob > 0:
            drop_mouse_prob = (torch.rand((batch_size,), device=device) < self.dropout_prob).view(
                -1, 1, 1
            )
            mouse_dropout_token = self.mouse_dropout_token.to(mouse_embed.dtype)
            mouse_embed = torch.where(drop_mouse_prob, mouse_dropout_token, mouse_embed)

            drop_keyboard_prob = (
                torch.rand((batch_size,), device=device) < self.dropout_prob
            ).view(-1, 1, 1)
            keyboard_dropout_token = self.keyboard_dropout_token.to(keyboard_embed.dtype)
            keyboard_embed = torch.where(drop_keyboard_prob, keyboard_dropout_token, keyboard_embed)

        actions_embed = torch.cat((mouse_embed, keyboard_embed), dim=-1)
        actions_embed = self.joint_mlp(actions_embed)

        # append initial action token
        initial_action_token = self.initial_action_token.expand(batch_size, -1, -1)
        actions_embed = torch.cat([initial_action_token, actions_embed], dim=1)
        return actions_embed
