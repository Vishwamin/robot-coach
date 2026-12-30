# Related work (a first check, not a full review)

Searched on 25 Dec 2026: four web searches (assist-as-needed with reinforcement learning; shared teleoperation under delay and loss; learned assistance and unseen human models; runtime shields over delayed links), then read the pages of the four closest results listed below, plus a teleoperation review and a wireless co-simulation paper read earlier. Other hits were seen only as titles and are NOT cited. This is not a systematic review: four searches cannot show that nothing similar exists.

## Closest work read

| Work | What it does | How it relates to this project |
|---|---|---|
| Pareek, Nisar, Kesavadas, *AR3n: A Reinforcement Learning-based Assist-As-Needed Controller for Robotic Rehabilitation* (arXiv 2303.00085) | Soft Actor-Critic sets the gain of an assisting controller in handwriting rehabilitation. Trained on a simulated "virtual patient", tested in simulation and with 8 healthy people. Reports less over-reliance than a rule-based controller. | Closest to my coach: RL trained on a simulated learner, compared with a rule-based assist-as-needed. It has a human study, which I do not. It does not model delay, test on unseen learner models, or score retention a week later. |
| Deng and Yang, *Residual Reinforcement Learning for Robot Teleoperation under Stochastic Delays* (arXiv 2605.15480) | LSTM state estimator plus a residual Soft Actor-Critic policy for a Franka arm under stochastic delays. MuJoCo and a physical arm, 0.037 m against 0.100 m for a baseline in simulation, 0.045 m on hardware. | Overlaps my link and estimator stage and is stronger: physics engine, real hardware, learned estimator. My contribution there is a transparent Kalman baseline, a loss and blackout sweep, and a fixed-point port, not better tracking. |
| Narasimhan, Bhat, Chinchali, *Safe Networked Robotics with Probabilistic Verification* (arXiv 2302.09182) | Models random communication delay as a Markov decision process and builds a runtime shield that filters remote commands to meet a chosen safety probability. Gridworld, car following, and an F1/10th car over WiFi. Does not model packet loss. | Prior art for a shield over a delayed link, with a probabilistic guarantee. My bounded shield is a simple slew limit and fading prediction with no probabilistic guarantee; theirs is the more principled design. |
| Smith, Srivastava, Amrutkar, Zhang, *Compensating for Time Delay in Risk-Sensitive Teleoperation* (arXiv 2612.06236) | Predicts the operator's delayed command with a mix of learned policies and blends it with the delayed command under confidence-gated shared control. 14-participant study. | Related to shared control under delay with a learned prediction; human study. I do not model operator risk preferences. |

Also read earlier: a 2026 teleoperation review (oaepublish.com/articles/ces.2026.07, first 100k of 159k characters) listing as open gaps miscalibrated learned assistance under delay, the need for runtime safety checks, and little end-to-end testing over realistic links; and a Sionna and Isaac Sim ROS 2 wireless co-simulation demo (arXiv 2610.08618).

## Not read, and needed before any claim of novelty
- Classical motor-learning work on the guidance hypothesis (that too much assistance can reduce learning), and the rehabilitation-robotics assist-as-needed literature. My coach rests on this idea, and I have cited none of it. Several search hits looked relevant but I did not open them.
- Smith predictor and passivity-based teleoperation under delay (Anderson and Spong onwards); wave-variable methods.
- Work on simulated human or learner models for assistive robots and on distribution shift in assistance policies. One search hit (He et al., *Learning Representations that Enable Generalization in Assistive Tasks*, PMLR v205) looks close to my transfer question but I did not read it.

## What I can honestly say
- Each piece has prior work: RL assist-as-needed, delay-aware estimation in teleoperation, and a runtime shield on a delayed link.
- I did not find, in these searches, a paper that tests an RL assistance coach on held-out learner models while scoring one-week retention, or that reports the negative probe result. That is a statement about four searches, not a claim of novelty.
- The contribution is a small, reproducible testbed with measured trade-offs and negative results, plus a fixed-point implementation of the receiver. It is not a new method that beats the state of the art.
