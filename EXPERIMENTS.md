### Dexterous Piano Track

#### Project Description

This track requires you to investigate how to teach a robot to play the piano. Recent
works have shown significant breakthroughs in robot skill levels across various locomotion and
manipulation tasks. One of the skills that best showcases human dexterity is playing the
piano. Equipping robots with human-level dexterity will be an important topic in future robot
learning.

#### Understanding Basic Concepts and Algorithms

The core of this paper uses human performance videos from YouTube as the learning target. By imitating the performance trajectories of human hands, combined with the corrective effect of reinforcement learning, the playing quality of individual pieces can reach a very high level—many pieces achieve an F1 of 0.9. However, things become much trickier when it comes to the general policy. The key issue is that finger trajectories cannot directly control the robotic arm; the arm is controlled through joints. Yet joint data is not as easy to obtain from the internet as finger trajectories—it requires computationally expensive RL to acquire. Therefore, the authors use the joint data obtained from training the song-specific policies in the first part to train the general policy. Since this part is computationally very expensive, only a small-scale dataset can be collected. At the same time, the mapping from finger trajectories to joint trajectories is a relatively simple problem. So the authors adopt a hierarchical training approach to make maximum use of the available data: the high-level policy is trained on a large amount of internet data to learn the mapping from piano notes to fingertip trajectories, while the low-level policy is trained on RL-generated data to learn the mapping from fingertip trajectories to joint angles.

#### Running Baselines
I selected three pieces—Petrunko_3, Adieu_5, and CanWeKissForever_1—and retrained each of them. Their F1 training curves and final demo videos are shown below.
<table>
  <tr>
    <td><img src="results/Petrunko_3.png" width="100%" /></td>
    <td><img src="results/Adieu_5.png" width="100%" /></td>
    <td><img src="results/CanWeKissForever_1.png" width="100%" /></td>
  </tr>
</table>
Consistent with the results reported in the paper.

For the Multi Task part, I used the checkpoint provided by the authors and selected the piece Forester_1; the final result is consistent with the paper.
```
Forester_1
Precision: 0.8099447513812154
Recall: 0.7417127071823204
F1: 0.6999283814200942
```

#### Algorithm Design
##### Single Task
In the performance video of Adieu_5, it can be observed that around 22-23s, the thumb and pinky of the robotic hand exhibit fairly noticeable jitter.

https://github.com/user-attachments/assets/d2a0c38e-e1d0-4f08-9581-660685cb417d

I suspect this is because the residual action is learned by RL, so when a key is held down for a long time, the residual action values fluctuate noticeably, which causes the finger jitter. Based on this, I tried adding a smoothness term for the residual action to the reward function to see whether it could suppress the numerical fluctuation of the residual action. Below are the F1 training curve and the corresponding video.
<img src="results/Adieu_5_residual_smooth.png" width="100%">

https://github.com/user-attachments/assets/43dd1635-8e75-4599-bdb9-14ae457aabda

Compared with the original experimental results, the peak F1 value is essentially unchanged, indicating that this smoothing does not improve the robotic hand's playing ability, which is as expected. Focusing on the finger jitter around 22-23s, the pinky jitter is visibly alleviated to some degree, which is a decent outcome. However, the thumb still jitters noticeably.

Next, I looked at the Adieu performance video on YouTube and found that during 22-23s, the human performer's thumb and pinky are placed at the very edge of the keys. Since the current algorithm deeply imitates the human finger trajectory, our prior action likely places the thumb outside the keyboard, in which case RL may not be able to correct the error introduced by the original video. So I tried increasing the residual factor from 0.03 to 0.075 to give RL more room for correction. Below are the F1 training curve and the performance video. The best F1 improved from around 0.90 to 0.945—a very significant improvement—and the performance in the video is better, proving that this improvement was successful.
<img src="results/Adieu_5_residual_factor_0.075.png" width="100%">

https://github.com/user-attachments/assets/53ff5654-8218-4a72-b614-43f95ef15f84

#### Multi Task
In the Multi Task part, the original paper mainly conducts ablation experiments, including a comparison between two-stage and one-stage training, and whether to perform representation learning on piano notes, etc. I see two potential improvements:
1. The hierarchical training paradigm—splitting into high-level and low-level training—leads to error accumulation: errors introduced by the high-level mapping further affect the downstream low-level policy. Moreover, the mapping from piano notes to fingertip trajectories lacks reinforcement learning, which I believe does not match how humans learn to play the piano.
2. The current approach to piano-note representation learning compresses the 88-dimensional binary piano state at each time step into a 16-dimensional continuous latent code while also aiming to encode spatial information. But compression inevitably causes information loss, and an autoencoder may not express spatial information well.

For the first point, the authors have already run ablation experiments, which show that one-stage training alone performs much worse than two-stage training. I think this is caused by two factors: first, the amount of joint data is small; second, the direct mapping from piano notes to joint angles does not follow the general patterns of human piano playing. So improving this point is probably not feasible for now.

I chose to improve the second point. The current piano-note representation learning converts the original 88-dimensional binary data into a 16-dimensional latent code, which may not be necessary. If we want to add spatial information to the original 88-dimensional data, we can simply compute the SDF value for each key directly. So I tried a new goal encoder that is parameter-free and deterministically interpretable: it directly maps the 88-dimensional binary goal frame to an 88-dimensional SDF (the normalized distance from each key's physical position to the nearest pressed key), normalized using a precomputed (88,88) pairwise key distance matrix KEY_PAIRWISE_DIST and the keyboard diagonal TOTAL_DIS. However, there was still a problem: the goals stored in the training datasets are AE latents, which cannot be decoded directly. So I wrote a new script that replays the expert actions with encoder=None to regenerate dataset_ll_raw.zarr / dataset_hl_raw.zarr containing the original binary goals. Finally, I retrained both the high-level and low-level policies; the average F1 over the five test pieces is 0.05 higher than the original average, showing that the direct 88-dimensional SDF representation is a better fit for the goal representation of the piano-playing task.
