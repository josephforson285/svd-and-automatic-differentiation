# Image compression with SVD, and automatic differentiation

Two core ideas behind machine learning, worked through in one [notebook](svd_autodiff_optimisation.ipynb):

1. **Singular value decomposition (SVD):** rebuilding an image from only part of its information.
2. **Automatic differentiation:** letting software compute exact derivatives, which is how neural networks are trained.

![Image rebuilt with 30%, 50% and 80% of its singular values](figures/svd_reconstructions.png)

**Topics covered:** linear algebra, low-rank approximation, gradients and Hessians, automatic differentiation (autograd, PyTorch, JAX), and visualising functions for optimisation.
