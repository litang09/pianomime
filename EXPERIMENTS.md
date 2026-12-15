### Dexterous Piano Track

#### Project Description

This track requires you to investigate how to teach a robot to play the piano. Recent
works have shown significant breakthroughs in robot skill levels across various locomotion and
manipulation tasks. One of the skills that best showcases human dexterity is playing the
piano. Equipping robots with human-level dexterity will be an important topic in future robot
learning.

#### Understanding Basic Concepts and Algorithms

本文的核心是采用了YouTube的人类演奏视频作为学习对象，通过模仿人手的演奏轨迹，在加上强化学习的校正效果，可以让单个曲目的演奏效果达到非常高的水准，不少曲目能够达到0.9的f1。但是到了general policy问题就变得十分麻烦，问题的关键在于，手指的轨迹并不能直接控制机械臂，机械臂需要关节来控制。然而关节的数据并不像手指轨迹那样容易从互联网中获得，而是需要用computationally expensive的RL来获取。因此作者利用第一部分song specific policy训练得到的关节数据来训练general policy。由于这部分计算代价十分昂贵，所以只能获取到小体量的数据集。但同时呢，从手指轨迹到关节轨迹的映射是一个比较简单的问题。所以作者采用了分层训练的方式，来最大限度地利用已有的数据。high level policy利用大量的互联网数据训练从piano notes到fingertip trajectory的映射，low level policy用强化学习得到的数据训练从fingertip trajectory到joint angles的映射。

#### Running Baselines
我挑选了三首曲子，分别是Petrunko_3, Adieu_5, CanWeKissFoerver_1, 分别重新训练，得到它们的f1 training curve和最后的演示视频展示如下
<table>
  <tr>
    <td><img src="results/Petrunko_3.png" width="100%" /></td>
    <td><img src="results/Adieu_5.png" width="100%" /></td>
    <td><img src="results/CanWeKissForever_1.png" width="100%" /></td>
  </tr>
</table>
与论文结果一致

Multi Task部分使用作者给出的ckpt，选择曲目Forester_1，最后的处理的结果与论文里一致
```
Forester_1
Precision: 0.8099447513812154
Recall: 0.7417127071823204
F1: 0.6999283814200942
```

#### Algorithm Design
##### Single Task
可以观察到Aideu_5的演奏视频里，22-23s左右机械手的大拇指和小拇指会出现比较明显的抖动。
<video src="results/Adieu_5.mp4" controls width="640"></video>
我认为这可能是因为Residual action是有RL学习而来的，因此如果出现长时间按键的话，会有比较明显的数值浮动，因此导致了手指的抖动现象。基于此，我尝试了在reward函数里添加Residual action的平滑项，看能否以此抑制Residual action的数值浮动，以下是f1 training curve和相应的视频。
<img src="results/Adieu_5_residual_smooth.png" width="100%">

<video src="results/residual_change_punishment_0.1.mp4" controls width="640"></video>

对比原实验结果，可以发现f1的最高值基本没有变化，说明这个平滑并不能提高机械手的演奏能力，这也是符合预期的。重点观察22-23s的手指抖动现象，可以明显发现小拇指的抖动现象得到了一定程度的缓解，取得了不错的效果。但是大拇指还是会明显地抖动。

接下来我去查看了YouTube上的Adieu演奏视频，发现22-23s的时间里，人类演奏者的大拇指和小拇指放到了琴键边缘的位置。因为目前的算法会深度模拟人类的手指轨迹，因此我们的prior action多半会导致大拇指放到琴键之外，这样的话强化学习可能也没办法纠正原视频带来的误差。于是我尝试把residual factor从0.03放大到0.075，给RL更多的修正空间，以下是f1 training curve和演奏视频。best f1从0.90左右提升到了0.945，是非常明显地提升，而且视频的演奏效果更好了，证明这次的改进取得了成功。
<img src="results/Adieu_5_residual_factor_0.075.png" width="100%">

<video src="results/residual_factor_0.075.mp4" controls width="640"></video>

#### Multi Task
Multi Task部分原论文主要是在做ablation experiment，包括two stage training和one stage training的对比，以及是否对piano note做表征学习等等。我觉得可以改进的地方有两点：
1. 分层训练的模式，分为high level和low level训练的话，会导致误差累积问题，high level的映射导致的误差会进一步影响到下一步的low level policy。而且从piano note到fingertip trajectory的映射缺乏强化学习，我觉得不符合人类学习钢琴演奏的规律。
2. 目前对piano note做表征学习的方式是把每一个时间步的88维binary piano state压缩成16维的连续latent code，同时给予空间信息。但是压缩难免会导致信息损失，而且autoencoder也不一定能够很好地表达空间信息。
第一点的话作者已经做过了ablation experiment，可以看出只使用one stage training的话效果要比two stage差很多。我觉得这可能是两方面导致的，一是因为关节数据的数量较少，而是直接从piano note到joint angles的映射并不符合人类演奏钢琴的一般规律。所以这一点的改进暂时应该不好做。
我选择对第二点做出改进。现在对piano notes做表征学习把原来的88维二值数据转换成16维的latent code。这样做可能不是必要的。如果想要在原来的88维数据上加空间信息，完全可以直接对每个按键算SDF值。于是我尝试了一个新的goal encoder，它是无参数，而且确定性可解释的：直接把 88 维二值 goal 帧映射为 88 维 SDF（每个琴键物理位置到最近被按下键的归一化距离），用预计算的 (88,88) 键间距离矩阵 KEY_PAIRWISE_DIST + 键盘对角线 TOTAL_DIS 归一化。但是这样做还会有一个问题，就是用于训练的数据集里面的goal存的是AE latent，没法直接解码。所以我又重写了一个脚本用 encoder=None 重放专家动作重新生成带原始二值 goal 的 dataset_ll_raw.zarr / dataset_hl_raw.zarr。最后重新跑high level policy和low level policy的训练，在测试集的五首曲子上跑出来的f1平均值比原平均值高出0.05，说明直接用88维SDF表征更符合钢琴演奏这个任务的目标表示。
