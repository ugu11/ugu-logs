---
title: "Diffusion-LM Improves Controllable Text Generation"
description: ""
date: 2026-12-15
tags: ["Generative AI", "Diffusion Models", "Controllable Text Generation", "Natural Language Processing"]
---


Standard diffusion models work on continuos data and are often applied to modalities such as images and videos, where they start with random Gaussian noise and iteratively remove that noise to create a new sample. Text data, however, is discrete and thus it requires a few modifications to the standard diffusion model. Diffusion-LM has two main modifications: i) an embedding function that maps discrete text into a continuous space, ii) rounding method to map vectors in the embedding space back to words. Now, let's take a deeper dive into each of these.

## End-to-end Training

As previously mentioned, the standard diffusion model works on data in a continuous space. Therefore, we need to map the discrete text into that continuous space. To this end, we define an embedding function $\text{EMB}(w_i)$ that maps each word $w_i$ into a vector. This way, a sequence $\mathbf{w}$ of length $n$ as $\text{EMB}(\mathbf{w}) = [\text{EMB}(w_1), ..., \text{EMB}(w_n)] \in \mathbb{R}^{nd}$. 

This embedding map function needs to be learned, and therefore the authors proposed a modification of the diffusion model training objective that jointly learns the diffusion model's parameters, and the standard method, as well as the word embeddings. They experimented with both random Gaussian embeddings and pre-trained word embeddings, however, they found that the latter are suboptimal for Diffusion-LM compared to the end-to-end training approach.

![Diffusion-LM's Markov chain: the standard denoising/noising steps between Gaussian noise x_T and x_0, extended with an embedding step from words w to x_0 and a rounding step from x_0 back to words.](./diffusion-lm/markov_chain.png)

This modification introduces a new "Embedding" transition on the Markov chain in the forward process $q_\phi(\text{x}_0 | \mathbb{w]}) = \mathcal{N}(\text{EMB}(\mathbf{w}), \sigma_o I)$, which corresponds to the embedding mapping of the text sequence $\mathbf{w}$. Since we need to map the discrete data into the continuous space, we also need to do the opposite to transfer the generated word embeddings to discrete text. To this end, we also need to introduce a new "Rounding" transition on the Markov chain in order in the reverse process $p_\theta(\mathbf{w} | \text{x}_0) = \prod_{i=1}^{n} p_{\theta}(w_i | x_i)$, where $p_{\theta}(w_i | x_i)$ is a softmax distribution.

