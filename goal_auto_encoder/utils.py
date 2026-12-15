from robopianist.suite.tasks import piano_with_shadow_hands_res
from robopianist.models.piano import Piano
from robopianist import music
import robopianist.models.piano.piano_constants as constants
import numpy as np
import pickle
import torch
import torch.nn as nn
import math

piano = Piano()
keys = piano.keys
FIRST_KEY_X = keys[0].pos[0]
FIRST_KEY_Y = keys[0].pos[1]
LAST_KEY_X = keys[-1].pos[0]
LAST_KEY_Y = keys[-1].pos[1]
keys_pos = np.array([key.pos for key in keys])

def get_keys_sdf(q_idx: torch.Tensor,
                  midi: torch.Tensor):
    # Transfer input parameters to np.array
    midi = midi.squeeze(1)
    if type(midi) == torch.Tensor:
        midi = midi.cpu().detach().numpy()
    if type(q_idx) == torch.Tensor:
        q_idx = q_idx.cpu().detach().numpy()
    total_dis = math.sqrt(constants.WHITE_KEY_LENGTH ** 2 + (keys_pos[-1][1] - keys_pos[0][1]) ** 2)
    ref_idx = np.where(midi == 1)[0]
    if len(ref_idx) == 0:
        ref_idx = np.array([0])
    min_dis = 100000
    for idx in ref_idx:
        # min_dis = min(min_dis, abs(keys[idx].pos[1] - keys[q_idx].pos[1]))
        dis = math.sqrt((keys_pos[idx][0] - keys_pos[q_idx][0]) ** 2 + (keys_pos[idx][1] - keys_pos[q_idx][1]) ** 2)
        if dis < min_dis:
            min_dis = dis
            # print('min_idx', idx)
    return min_dis / total_dis

# Keyboard diagonal length, used to normalize SDF values (same as get_keys_sdf)
TOTAL_DIS = math.sqrt(constants.WHITE_KEY_LENGTH ** 2 + (keys_pos[-1][1] - keys_pos[0][1]) ** 2)
# (88, 88) pairwise Euclidean distances between the physical positions of all keys,
# restricted to the first two coordinates (x, y) exactly like get_keys_sdf does
KEY_PAIRWISE_DIST = np.sqrt(
    ((keys_pos[:, None, :2] - keys_pos[None, :, :2]) ** 2).sum(axis=-1)
).astype(np.float32)

def get_keys_sdf_dense(midi):
    # Compute the normalized SDF at ALL 88 key positions for a batch of goals
    # midi: (..., 88) binary goal states
    # return: (..., 88) float32, SDF value at each key position
    # If no key is pressed, the SDF is set to 1.0 (max distance) everywhere
    orig_shape = np.asarray(midi).shape
    midi = np.asarray(midi).reshape(-1, 88)
    out = np.empty((midi.shape[0], 88), dtype=np.float32)
    for i in range(midi.shape[0]):
        pressed_idx = np.nonzero(midi[i] > 0.5)[0]
        if len(pressed_idx) == 0:
            out[i] = 1.0
        else:
            out[i] = KEY_PAIRWISE_DIST[pressed_idx].min(axis=0) / TOTAL_DIS
    return out.reshape(orig_shape)

class SDFGoalEncoder(nn.Module):
    # Deterministic, parameter-free drop-in replacement for the AE encoder:
    # maps binary goal frames directly to their SDF vectors over all 88 keys
    def __init__(self):
        super(SDFGoalEncoder, self).__init__()
        self.register_buffer('key_dist', torch.from_numpy(KEY_PAIRWISE_DIST), persistent=False)
        self.total_dis = TOTAL_DIS

    def forward(self, goal):
        # goal: (..., 88) or (..., 88, 1) binary goal frames
        # return: (..., 88) SDF vectors
        if goal.dim() >= 2 and goal.shape[-1] == 1:
            goal = goal.squeeze(-1)
        shape = goal.shape
        x = goal.reshape(-1, 88).float()
        # > 0 works both for raw {0,1} goals and for {-1,1} goals normalized
        # with min=0/max=1 stats (as done by multi_task dataset normalization)
        pressed = x > 0
        dist = self.key_dist.unsqueeze(0).expand(x.shape[0], -1, -1)
        dist = dist.masked_fill(~pressed.unsqueeze(-1), float('inf'))
        sdf = dist.min(dim=1).values
        sdf = torch.where(torch.isinf(sdf), torch.ones_like(sdf), sdf / self.total_dis)
        return sdf.reshape(shape)

    def forward_without_sampling(self, goal):
        return self.forward(goal)

def get_point_sdf(q: torch.Tensor,
                  midi: torch.Tensor):
    # Transfer input parameters to np.array
    midi = midi.squeeze(1)
    if type(midi) == torch.Tensor:
        midi = midi.cpu().detach().numpy()
    if type(q) == torch.Tensor:
        q = q.cpu().detach().numpy()
    total_dis = math.sqrt(constants.WHITE_KEY_LENGTH ** 2 + (keys[-1].pos[1] - keys[0].pos[1]) ** 2)
    ref_idx = np.where(midi == 1)[0]
    if len(ref_idx) == 0:
        ref_idx = np.array([0])
    min_dis = 100000
    for idx in ref_idx:
        # min_dis = min(min_dis, abs(keys[idx].pos[1] - keys[q_idx].pos[1]))
        dis = math.sqrt((keys[idx].pos[0] - q[0]) ** 2 + (keys[idx].pos[1] - q[1]) ** 2)
        if dis < min_dis:
            min_dis = dis
            # print('min_idx', idx)
    return min_dis / total_dis

if __name__ == '__main__':
    q_idx = torch.randint(0, 88, (1, ))
    midi = torch.zeros((88, 1))
    midi[23] = 1
    midi[66] = 1
    print(q_idx)
    print(get_keys_sdf(q_idx[0], midi))
