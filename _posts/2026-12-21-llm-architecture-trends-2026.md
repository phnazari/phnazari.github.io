---
layout: post
title: "LLM Architecture Trends 2026"
description: Reflections on efficient attention, depth recurrence, and residual connections in 2026, with an outlook on architecture research in 2027.
tags: Deep-Learning Architectures
date: 2026-12-21
published: true
related_posts: false
_styles: |
  .post .post-title,
  .post-content h2 {
    color: var(--global-theme-color);
  }
  .post-content h2 {
    font-weight: 500;
    line-height: 1.35;
  }
  .post-content h2 {
    font-size: 1.5rem;
    margin: 2rem 0 0.75rem;
  }
  .post-content p > strong:first-child {
    font-weight: 700;
  }
  .post-content h2#references {
    color: var(--global-text-color);
    font-size: 1rem;
    font-weight: 700;
  }
  .post-content .reversefootnote {
    display: none;
  }
---

As the year is coming to an end, I find myself reflecting on the big trends in LLM architecture research in 2026. I can’t help but feel excited seeing so much movement in academia and large scale open source pretraining. At a high level, I would single out the following trends taking models beyond the classic pre-norm transformer:

## Efficient Language Modeling Continues

There is continued interest in efficient language modeling. One can identify two schools of thought, both of which approximate dense softmax attention:

**Linear Attention.** The first school of thought studies linearized approximation of the nonlinear softmax primitive. The most prominent examples are Gated DeltaNet (Qwen 4)[^qwen4], Kimi Delta Attention (Kimi Linear)[^kimi-linear] and, most recently, Gated DeltaProduct (Nemotron 4[^nemotron4] and Mistral 5[^mistral5]). Originally used mostly by Chinese open source models, more American and European open source models are starting to adopt linear attention (which I consider my very personal Christmas miracle).

**Sparse Attention.** The second school of thought approximates dense softmax attention by sparsification instead of linearization. The most famous examples are sliding window attention (SWA, f.e. used by Gemma 3)[^gemma3] and DeepSeek Sparse Attention (DSA, f.e. used by Mistral 5 Flash and GLM-5.3-Flash)[^mistral5]<sup>, </sup>[^glm53-flash]. As labs are pushing the Pareto frontier of efficient language modeling, these two approaches can also be combined.[^mistral5]<sup>, </sup>[^glm53-flash]

## A New Incarnation of Recurrences

The above-mentioned linear attention variants can be written as recurrences over time. Over the last year, there has been increasing interest in LLM architectures that recur over depth instead! I again differentiate between two families of architectures that recur over depth.

**Looped Models.** The first family, Looped Models, has enjoyed a lot of attention from academia, open source labs[^inkling]<sup>, </sup>[^glm54], and closed source frontier labs.

While I believe academia and open source are probably more or less on top of the latest advancements in linear attention, frontier labs likely have an information advantage over academia when it comes to depth recurrences. The research community is only slowly (or quickly, a question of perspective) starting to develop an intuition for the general behavior of looped models at scale. Schwethelm et al., for example, proposed a new family of scaling laws, finding looped models to be less FLOP efficient than untied ones.

The field is still exploring different looping recipes. It seems to agree on a prelude/core/coda setup, which runs the first and last layers (the prelude and the coda) of an architecture once, while looping the middle ones (the core).[^huginn] Furthermore, input injections seem to help most of the time.[^chen-scaling] The exact ratio and parametrization of these ingredients are still being explored.

**Full Bandwidth Mechanisms.** Looped models explicitly recur over depth, without decoding tokens between loops. The second family introduces depth recursions implicitly across decode steps. The so-called full-bandwidth transformer[^full-bandwidth] passes activations from one token to the next, implicitly introducing a form of looping. Similarly, recirculation[^recirculation] feeds representations from later layers to earlier during and across tokens.

The exact benefit of increased recursive depth is not fully established yet. And while some people are trying to push for deeper models[^huginn]<sup>, </sup>[^loom], there is evidence of diminishing returns beyond a recursive depth of two to three in some settings.[^inkling] In particular, Inkling only loops 3 times.[^inkling] And word on the street is that other frontier labs are in the same ballpark.

For 2027, I am expecting insights into the benefit of deep looped models. I also expect more interest in the connection between looping and latent reasoning, which would be an interesting perspective on looped models but might require a larger recursive depth.

## Revisiting Residual Connections

This year, there was an extensive effort to revisit the residual connections in favor of more expressive depth mixing variants. Once again, I identify two distinct but related architectural components.

**Hyperconnections**[^hyperconnections]<sup>, </sup>[^mhc] expand the residual stream. Each token carries a two-dimensional tensor instead of just a vector. This design is adopted by the latest DeepSeek models[^deepseek4] as well as Mistral 5[^mistral5].

**(Block) Attention Residuals** keep an explicit table of previous layer representations and are, for example, used by Kimi[^attnres] and Inkling[^inkling]. Here, every layer then attends to the previous layers’ representations to form its input. In our recent work, we show that both hyperconnections and attention residuals can be formalized as different instantiations of a Depth Memory framework.[^depth-memory]

There seems to be initial evidence that looped models work well with residual methods. Inkling, for example, combines attention residuals with looping.[^inkling] In 2027, I expect more models to exploit such combinations.

## An Outlook for Architecture Research in 2027

Besides the above-mentioned predictions for architecture research in 2027, I expect there to be increased interest in the effect of architecture beyond pretraining. In particular, I expect the emergence of architectures that are co-designed with different objectives.

For example, I predict new insights into the interplay between architecture design and continual learning. A lifelong continual learner requires a bounded state and the ability to learn at test time, and both these capabilities benefit greatly from architectural co-design.

## References

[^qwen4]: Qwen Team. [*Qwen 4*](https://github.com/QwenLM/Qwen4/blob/main/README.md). GitHub, 2026.

[^kimi-linear]: Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). arXiv:2510.26692, 2025.

[^nemotron4]: NVIDIA. [*NVIDIA Open Models Advance Frontier for Enterprises and Industries*](https://nvidianews.nvidia.com/news/nvidia-open-models-advance-frontier-for-enterprises-and-industries). December 1, 2026.

[^mistral5]: Mistral AI. [*Mistral 5 Flash Preview*](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). Hugging Face, December 17, 2026.

[^gemma3]: Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). arXiv:2503.19786, 2025.

[^glm53-flash]: Z.ai. [*GLM-5.3-Flash: Frontier Intelligence, Flash Cost*](https://z.ai/blog/glm-5.3-flash). August 26, 2026.

[^inkling]: Thinking Machines Lab. [*Introducing Inkling 2 Mini*](https://thinkingmachines.ai/news/inkling-2-mini/). November 20, 2026.

[^glm54]: Z.ai. [*GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*](https://z.ai/blog/glm-5.4?lang=en). November 23, 2026.

[^huginn]: Jonas Geiping et al. [*Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*](https://arxiv.org/abs/2502.05171). arXiv:2502.05171, 2025.

[^chen-scaling]: Zixi Chen, Akshay Vegesna, Samip Dahal, and Andrew Gordon Wilson. [*How Model Growth, Recursion, and Boundary Operators Influence Scaling Exponents*](https://arxiv.org/abs/2609.19107). arXiv:2609.19107, 2026.

[^full-bandwidth]: Xi Wang et al. [*Full-bandwidth transformer*](https://arxiv.org/abs/2608.08888). arXiv:2608.08888, 2026.

[^recirculation]: Michael C. Mozer et al. [*Recirculation*](https://arxiv.org/abs/2608.17981). arXiv:2608.17981, 2026.

[^loom]: Di He et al. [*Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts*](https://arxiv.org/abs/2610.01153). arXiv:2610.01153, 2026.

[^hyperconnections]: Defa Zhu et al. [*Hyper-Connections*](https://arxiv.org/abs/2409.19606). ICLR, 2025.

[^mhc]: Zhenda Xie et al. [*mHC: Manifold-Constrained Hyper-Connections*](https://arxiv.org/abs/2512.24880). arXiv:2512.24880, 2025.

[^deepseek4]: DeepSeek-AI. [*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*](https://arxiv.org/abs/2606.19348). arXiv:2606.19348, 2026.

[^attnres]: Kimi Team. [*Attention Residuals*](https://arxiv.org/abs/2603.15031). arXiv:2603.15031, 2026.

[^depth-memory]: David González-Martínez, Philipp Nazari, T. Konstantin Rusch, and Shiwei Liu. [*Depth Memory*](https://arxiv.org/abs/2610.18809). arXiv:2610.18809, 2026.
