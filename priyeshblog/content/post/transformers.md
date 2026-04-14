+++
date = '2026-04-11T14:04:03-07:00'
title = 'Transformers'
+++

# The Residual Stream in Transformers

##### This post will detail the modern decoder only Transformer architecture, first introduced by the paper "Attention is all you need" followed by more posts on architecture updates such as ROPE, Grouped Query Attention, etc. I intend to revisit these fundamentals and look at them through the lens of interpretability.

<!--more-->

The residual stream represents a single stream of information from the input token to the output token. The information in the residual stream changes due to vector additions from the Self Attention and the MLP blocks.

The residual stream is initialized in the first layer, also known as the embedding layer:

$$
R^{(0)}_t = E[x_t] + p_t
$$

We can then define the residual stream as the accumulation of updates across layers:

$$
R^{(L)} = R^{(0)} + \sum_{\ell=1}^{L} f_\ell\big(R^{(\ell-1)}\big)
$$

Looking more closely at a single layer, self-attention and the MLP are the only components that update the residual stream:

$$
R^{(l)} = R^{(l-1)} + Attn^{(l)} + MLP^{(l)}
$$

### Understanding the role of the Embedding Layer

The Embedding layer has two roles: translating the textual input into vectors and to help the model map relative token positions.

#### Embedding space 

The embedding space, $E$, is a learned representation space that acts like a shared communication medium that convert the input and output tokens to vector embeddings of dimension $d_{model}$ and vice versa. Due to this unique utility of the embedding space, according to [][][], one can gather patterns of similar tokens and loosely interpret how the model has learnt them. 

The embedding space is a very interesting space, especially to gather model specific linguistic data. Does the model consider tokens related to morally good actions similar to those related to morally bad actions? Does the model have an understanding of morals? Some very interesting questions arise in this space.

#### Positional Encoding 

The transformer architecture lacks recurrence, so we need something to help the model understand sentence structure. Positional encodings is used to inject token order information into the input embeddings - also enabling the transformer to process tokens in parallel rather than sequentially. In the "Attention is All You Need" paper, fixed, non learned sinusoidal functions were used to represent the sentence structure. 

The sinusoidal positional encoding is defined as:

$$
PE(pos, 2i) = \sin\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)
$$

$$
PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)
$$

where *pos* is the position and *i* is the dimension. They enable the model to capture relative positions, since for any fixed offset $\phi$, the positional encoding $PE(pos + \phi)$ can be expressed as a linear function of $PE(pos)$.


### Understanding Self Attention

Self Attention allows a model to attend to and learn relationships between tokens. We first look into how Attention is computed. We map a query and a set of key-value pairs to an output. The output is computed as a weighted sum of the values, where the weight assigned to each value is a function of the query with the corresponding key. 

Most models employ Multi Head Attention, but we can look at Attention for single head first. 


#### Scaled Dot Product Attention

The self-attention mechanism is defined as:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Each of the matrices Query (Q), Key (K), and Value (V) are formed by multiplying the input token representations with learned projection matrices:

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

where $W_Q, W_K, W_V \in \mathbb{R}^{d_{\mathrm{model}} \times d_k}$

$X \in \mathbb{R}^{n \times d_{\text{model}}}$ represents the input sequence of token embeddings (or residual stream states), and \(W_Q, W_K, W_V\) are trainable parameters that project the input into different representation subspaces used for computing attention. 

##### What can Self Attention mean intuitively?

In attention, each token is projected into three representations:

- **Query**: what am I looking for?
- **Key**: what do I contain?
- **Value**: what information do I pass?


#### Multi head Attention

Multi-head self-attention is defined as:

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\text{head}_1, \dots, \text{head}_h) W_O
$$

where each head is given by:

$$
\text{head}_i = \mathrm{Attention}(QW_Q^{(i)},\; KW_K^{(i)},\; VW_V^{(i)})
$$

and attention is:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

and $
W_O \in \mathbb{R}^{(h \cdot d_k) \times d_{\text{model}}}
$ where $h$ is the number of attention heads and $d_k$ is the dimensionality of each head. W_O compresses the Self Attention from each head and brings them back to the model dimension $d_{model}$.

##### What is the purpose of each head?

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. These heads operate indepdently and are processed in parallel with each other. Each head can learn different patterns:

- syntax
- coreference
- long range dependencies
- etc

$W_O$ combines the information from each head into one, completely controlling how much each head can contribute to the final attention output. What does each head contribute and how much?


### Understanding Feedforward Network (MLP) 

In each transformer layer, the MLP applies a position-wise nonlinear transformation to the residual stream:

$$
\mathrm{MLP}(x) = \sigma(x W_1 + b_1)\, W_2 + b_2
$$

where:
- $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ projects to a higher-dimensional space,
- $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ projects back to the model dimension,
- $\sigma(\cdot)$ is a nonlinear activation function (e.g., ReLU or GELU).

The MLP operates independently on each token, transforming features without mixing information across positions.

How do these MLPs affect the representation inside the vectors? Semantically, what is their purpose? Is it do condense and highlight information of perceived importance?






