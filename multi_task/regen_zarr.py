import sys
directory = 'pianomime'
if directory not in sys.path:
    sys.path.append(directory)
"""
Regenerate dataset_ll_raw.zarr / dataset_hl_raw.zarr with RAW binary goals.

The committed zarrs store AE-encoded 16-dim goal latents, which cannot be
decoded back to binary goals. This script replays the recorded expert actions
(LL) / zero-action demo rollouts (HL) through the environment and records the
observation with encoder=None (raw goals), then writes the zarr directly.

Output layout (consumable by multi_task/dataset.py):
  data/state        (N, obs_dim) float32
  data/action       (N, act_dim) float32
  meta/episode_ends (num_episodes,) int64

LL obs  = 4 x [goal 88, demo 36] (interleaved) + q_hand 54 + v_hand 54 + q_piano 88 = 692
LL act  = 46 (policy action, trailing 47th dim of the recorded file is dropped)
HL obs  = 4 x ... : goal 11 x 88 = 968 + fingertip 36 = 1004
HL act  = 4 x [fingertip 36, fingering zeros 10] = 184

Run from the repo parent, e.g.:
  python pianomime/multi_task/regen_zarr.py --dataset ll --write
  python pianomime/multi_task/regen_zarr.py --dataset hl --write
"""
import argparse
import os
import pickle

import numpy as np
import zarr
from tqdm.auto import tqdm

from utils import get_flattend_obs, get_env_hl

from robopianist.suite.tasks import piano_with_shadow_hands_res
from robopianist.wrappers.deep_mimic import DeepMimicWrapper
from robopianist.wrappers.residual import ResidualWrapper
from robopianist.wrappers.evaluation import MidiEvaluationWrapper
from dm_env_wrappers import CanonicalSpecWrapper, SinglePrecisionWrapper, DmControlWrapper
from robopianist.wrappers.dm2gym import Dm2GymWrapper
from mujoco_utils import composer_utils


def load_note_traj(clip):
    for sub in ('dataset/notes', 'dataset/notes_test'):
        path = os.path.join(sub, clip + '.pkl')
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
    return None


def build_env_ll(clip, demos_lh, demos_rh, trim, lookahead=10):
    # Same construction as utils.get_env_ll, but with the demo trajectories
    # passed in explicitly (multi_task/trajectories is empty; demos come from
    # dataset/high_level_trajectories)
    note_traj = load_note_traj(clip)
    task = piano_with_shadow_hands_res.PianoWithShadowHandsResidual(
        note_trajectory=note_traj,
        change_color_on_activation=True,
        trim_silence=trim,
        control_timestep=0.05,
        disable_hand_collisions=True,
        disable_forearm_reward=True,
        disable_fingering_reward=False,
        midi_start_from=0,
        n_steps_lookahead=lookahead,
        gravity_compensation=True,
        residual_factor=0.03,
        shift=0,
        enable_joints_vel_obs=True,
        fingering_lookahead=False,
    )
    env = composer_utils.Environment(
        recompile_physics=False, task=task, strip_singleton_obs_buffer_dim=True
    )
    env = DeepMimicWrapper(env,
                           demonstrations_lh=demos_lh,
                           demonstrations_rh=demos_rh,
                           remove_goal_observation=False,
                           mimic_z_axis=False,
                           n_steps_lookahead=lookahead)
    env = ResidualWrapper(env,
                          demonstrations_lh=demos_lh,
                          demonstrations_rh=demos_rh,
                          demo_ctrl_timestep=0.05,
                          enable_ik=True,
                          external_demo=False)
    env = MidiEvaluationWrapper(environment=env, deque_size=1)
    env = CanonicalSpecWrapper(env, clip=True)
    env = SinglePrecisionWrapper(env)
    env = DmControlWrapper(env)
    env = Dm2GymWrapper(env)
    return env.env


def auto_trim(demos_lh):
    # Heuristic used by utils.get_env_ll / get_env_hl
    length = demos_lh.shape[0]
    return not (length >= 600 or length < 500)


def replay_ll(clip, actions, trim):
    demos_dir = 'dataset/high_level_trajectories'
    demos_lh = np.load(os.path.join(demos_dir, clip + '_left_hand_action_list.npy'))
    demos_rh = np.load(os.path.join(demos_dir, clip + '_right_hand_action_list.npy'))
    if trim == 'auto':
        trim_flag = auto_trim(demos_lh)
    else:
        trim_flag = trim == 'true'
    env = build_env_ll(clip, demos_lh, demos_rh, trim_flag)

    rows, acts = [], []
    timestep = env.reset()
    for t in range(actions.shape[0]):
        # The zarr stores the 46-dim policy action; the env takes 47 dims
        # with a trailing zero appended (same as eval_low_level.py)
        a46 = actions[t, :46]
        obs = get_flattend_obs(timestep, lookahead=3,
                               exclude_keys=['fingering', 'prior_action'],
                               encoder=None, sampling=False,
                               concatenate_keys=['goal', 'demo'])
        rows.append(obs.astype(np.float32))
        acts.append(a46.astype(np.float32))
        timestep = env.step(np.append(a46, 0))
        if timestep.last():
            break
    return np.asarray(rows), np.asarray(acts)


def replay_hl(clip, trim):
    # Zero-action rollout: the DeepMimic/Residual wrappers drive the hands
    # along the demo trajectories (same scheme as tutorial step 4)
    env, _ = get_env_hl(clip, lookahead=10)
    rows, acts = [], []
    timestep = env.reset()
    while True:
        goal = get_flattend_obs(timestep, lookahead=10,
                                exclude_keys=['fingering', 'hand', 'demo',
                                              'prior_action', 'q_piano'],
                                encoder=None, sampling=False)
        lh, rh = env.task.get_fingertip_pos(env.physics)
        ft = np.concatenate((lh, rh), axis=0).flatten()
        rows.append(np.concatenate([goal, ft]).astype(np.float32))
        # HL action row = 4 consecutive steps of [fingertip 36, fingering 0s]
        # (eval_high_level appends 10 zero fingering dims to the 36-dim action)
        chunk = np.concatenate([np.concatenate([ft, np.zeros(10)]) for _ in range(4)])
        acts.append(chunk.astype(np.float32))
        timestep = env.step(np.zeros(env.action_spec().shape))
        if timestep.last():
            break
    return np.asarray(rows), np.asarray(acts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ll', 'hl'], required=True)
    parser.add_argument('--out-zarr', default=None,
                        help='default pianomime/dataset_<name>_raw.zarr')
    parser.add_argument('--clip-dir', default=None,
                        help='dir with per-clip actions (ll) ; default dataset/low_level_policies')
    parser.add_argument('--trim', choices=['auto', 'true', 'false'], default='auto')
    parser.add_argument('--write', action='store_true',
                        help='write the raw zarr (otherwise replay only)')
    parser.add_argument('--limit', type=int, default=None,
                        help='only replay the first N clips (for quick tests)')
    args = parser.parse_args()

    if zarr.__version__.split('.')[0] >= '3':
        print('WARNING: zarr %s detected. v3 writes v3-format stores by default; '
              'if multi_task/dataset.py (zarr v2 reader) fails on the output, '
              'run this script with zarr<3.' % zarr.__version__)

    if args.dataset == 'll':
        clip_dir = args.clip_dir or 'dataset/low_level_policies'
        clips = sorted(d for d in os.listdir(clip_dir)
                       if os.path.isdir(os.path.join(clip_dir, d)))
    else:
        clip_dir = 'dataset/high_level_trajectories'
        clips = sorted({f.rsplit('_left_hand_action_list.npy', 1)[0]
                        .rsplit('_right_hand_action_list.npy', 1)[0]
                        for f in os.listdir(clip_dir) if f.endswith('.npy')})
    if args.limit:
        clips = clips[:args.limit]
    print('%d clips to replay' % len(clips))

    episodes = []   # (clip, rows, acts)
    for clip in tqdm(clips, desc='Replay clips'):
        try:
            if args.dataset == 'll':
                actions = np.load(os.path.join(clip_dir, clip, 'actions_{}.npy'.format(clip)))
                rows, acts = replay_ll(clip, actions, args.trim)
            else:
                rows, acts = replay_hl(clip, args.trim)
        except Exception as exc:
            print('[skip] %s: %s' % (clip, exc))
            continue
        episodes.append((clip, rows, acts))

    if not episodes:
        print('nothing replayed, nothing written')
        return

    obs_dim = episodes[0][1].shape[1]
    act_dim = episodes[0][2].shape[1]
    for clip, rows, acts in episodes:
        if rows.shape[1] != obs_dim or acts.shape[1] != act_dim:
            print('[inconsistent dims] %s: obs %s, act %s (expected %d/%d)' %
                  (clip, rows.shape, acts.shape, obs_dim, act_dim))

    if not args.write:
        print('\ndry run only (add --write to write the raw zarr)')
        return

    out_path = args.out_zarr or 'pianomime/dataset_{}_raw.zarr'.format(args.dataset)
    total = sum(rows.shape[0] for _, rows, _ in episodes)
    out = zarr.open(out_path, mode='w')
    out.create_dataset('data/state', shape=(total, obs_dim),
                       chunks=(min(total, 8952), obs_dim), dtype='f4')
    out.create_dataset('data/action', shape=(total, act_dim),
                       chunks=(min(total, 17898), act_dim), dtype='f4')
    new_bounds = []
    pos = 0
    for clip, rows, acts in episodes:
        L = rows.shape[0]
        out['data/state'][pos:pos + L] = rows
        out['data/action'][pos:pos + L] = acts
        pos += L
        new_bounds.append(pos)
    out.create_dataset('meta/episode_ends', data=np.array(new_bounds, dtype=np.int64))
    print('wrote %s: state (%d, %d), action (%d, %d), %d episodes' %
          (out_path, total, obs_dim, total, act_dim, len(new_bounds)))


if __name__ == '__main__':
    main()
