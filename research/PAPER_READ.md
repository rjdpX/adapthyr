LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning — Bo Liu et al., 2023

Recommended reading sequence

 ### 1. First understand the benchmark and data

 LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning — Bo Liu et al., 2023. arXiv:2306.03310 (https://arxiv.org/abs/2306.03310)
 TL;DR: Establishes LIBERO’s task suites, demonstrations, and knowledge-transfer motivation. Read before choosing tasks or interpreting benchmark results.

 What Matters in Learning from Offline Human Demonstrations for Robot Manipulation — Ajay Mandlekar et al., 2021. arXiv:2108.03298 (https://arxiv.org/abs/2108.03298)
 TL;DR: Studies how data quality, algorithm choices, and stopping criteria affect learning from robot demonstrations. Useful context for making fair, reproducible imitation-learning comparisons.

 ### 2. Learn the adaptation building blocks

 Parameter-Efficient Transfer Learning for NLP — Neil Houlsby et al., 2019. arXiv:1902.00751 (https://arxiv.org/abs/1902.00751)
 TL;DR: A foundational adapter design: small task-specific modules are trained while the main network remains fixed. It helps explain the independent-adapter baseline, though its experiments are in NLP.

 LoRA: Low-Rank Adaptation of Large Language Models — Edward Hu et al., 2021. arXiv:2106.09685 (https://arxiv.org/abs/2106.09685)
 TL;DR: Represents an update to a weight matrix using two smaller low-rank matrices. Helpful if you choose LoRA adapters, but don’t assume it is automatically the right adapter type for LIBERO.

 ### 3. Distinguish direct conditioning from generated weights

 FiLM: Visual Reasoning with a General Conditioning Layer — Ethan Perez et al., 2018. arXiv:1709.07871 (https://arxiv.org/abs/1709.07871)
 TL;DR: A simple way to condition a network by scaling and shifting its activations. It gives a concrete contrast to an adapter that changes model parameters.

 HyperNetworks — David Ha, Andrew Dai, and Quoc Le, 2016. arXiv:1609.09106 (https://arxiv.org/abs/1609.09106)
 TL;DR: Introduces one network generating another network’s weights—the core generator/target-model idea behind a hypernetwork.

 Meta-Learning with Latent Embedding Optimization (LEO) — Andrei Rusu et al., 2018. arXiv:1807.05960 (https://arxiv.org/abs/1807.05960)
 TL;DR: Learns a low-dimensional representation from which model parameters can be generated, then adapts in that latent space. Relevant to latent optimization, but demonstrated on few-shot classification, not robotic adapter generation.

 ### 4. Understand retention and close robotics comparisons

 Continual learning for robotics: Definition, framework, learning strategies, opportunities and challenges — Timothée Lesort et al., 2020. DOI: 10.1016/j.inffus.2019.12.004 (https://doi.org/10.1016/j.inffus.2019.12.004)
 TL;DR: A robotics-focused overview of continual-learning problems and evaluation challenges. Useful for understanding which continual-learning assumptions fit this project.

 A Comprehensive Survey of Continual Learning: Theory, Method and Application — Liyuan Wang et al., 2023. arXiv:2302.00487 (https://arxiv.org/abs/2302.00487)
 TL;DR: A broad taxonomy of forgetting, transfer, and stability–plasticity tradeoffs. Skim the taxonomy first; it need not become a separate deep-reading project.

 LOTUS: Continual Imitation Learning for Robot Manipulation Through Unsupervised Skill Discovery — Weikang Wan et al., 2024. DOI: 10.1109/ICRA.2024.10611129 (https://doi.org/10.1109/ICRA.2024.10611129)
 TL;DR: Builds and composes a continually updated skill library from demonstrations. Important comparison for the reusable skills motivation, though the mechanism is not the same as generating adapter weights.

 CRIL: Continual Robot Imitation Learning via Generative and Prediction Model — Chongkai Gao et al., 2021. DOI: 10.1109/IROS.2021.9636069 (https://doi.org/10.1109/IROS.2021.9636069)
 TL;DR: Uses a generative/prediction model to produce pseudo-trajectories for continual robot imitation learning. Relevant to retention and replay, not the proposal’s adapter generator.

 Think Small, Act Big: Primitive Prompt Learning for Lifelong Robot Manipulation — Yuan-Qi Yao et al., 2025. arXiv:2504.00420 (https://arxiv.org/abs/2504.00420)
 TL;DR: Learns reusable prompts intended to capture shared skill primitives. Particularly relevant to the movement-reuse motivation, and worth examining carefully for conceptual overlap.

 ### 5. Then read the closest papers already in your folder

 Prioritize TAIL, Continual Learning with Hypernetworks, WIZARD, and CLARE. Together with HyperVLA and HyperFormer, they connect adapter learning, hypernetwork generation, and robotic continual learning. The supplied WIZARD, CLARE, and Think Small,
 Act Big papers make novelty assessment especially important: their actual methods and experimental settings need comparison before making any originality claims.

 If you want the shortest useful path

 Start with LIBERO → Houlsby adapters → HyperNetworks → LEO → Continual Learning with Hypernetworks → TAIL → WIZARD/CLARE → Think Small, Act Big. Add the demonstration-learning paper before designing experiments, and use the continual-learning
 surveys as references when defining retention and transfer metrics.

 These are recommendations, not a completed literature review. Abstracts and bibliographic records can identify relevance, but their methods, results, limitations, and overlap should be checked in the original papers before relying on them. I
 haven’t changed your roadmap or downloaded papers.