# Image compression with SVD, and automatic differentiation

Two core ideas behind machine learning, worked through in one [notebook](svd_autodiff_optimisation.ipynb):

1. **Singular value decomposition (SVD):** rebuilding an image from only part of its information.
2. **Automatic differentiation:** letting software compute exact derivatives, which is how neural networks are trained.

![Image rebuilt with 30%, 50% and 80% of its singular values](figures/svd_reconstructions.png)

**Topics covered:** linear algebra, low-rank approximation, gradients and Hessians, automatic differentiation (autograd, PyTorch, JAX), and visualising functions for optimisation.

## 1. Rebuilding an image with SVD

A grayscale image is a matrix of numbers, here 600 × 800. SVD splits it into 600 layers ordered by importance, so keeping only the first *k* gives an approximation of the original.

| Layers kept | k | Numbers stored, compared with the original |
|---|---:|---:|
| 30% | 180 | 53% |
| 50% | 300 | 88% |
| 80% | 480 | 140% |

At this size, the 30% version already looks very close to the others. Keeping more layers does not always save space: each one needs 600 + 800 + 1 numbers, so above about 57% (k = 342) the SVD version is larger than the original image.

## 2. Gradients and Hessians

For $f(x) = x_1^2 e^{1 - x_1^2} - 20.25\,(x_1 - x_2)^2$ at $(0, -1)$, `autograd` gives:

$$
\nabla f = \begin{bmatrix} -40.5 \\ 40.5 \end{bmatrix}, \qquad
H = \begin{bmatrix} -35.06 & 40.5 \\ 40.5 & -40.5 \end{bmatrix}
$$

## 3. PyTorch and JAX compared

Both libraries differentiate $f(x) = (x_1^2 + x_2 - 11)^2 + (x_1 + x_2^2 - 7)^2$ at $(1, -1)$ and give the same gradient, $[-54, -2]$.

This is Himmelblau's function, a standard test for optimisation algorithms. It has four equally good minimum points, so where an algorithm ends up depends on where it starts.

| Surface | Contours |
|---|---|
| ![3D surface of the function](figures/surface.png) | ![Contour plot of the function](figures/contour.png) |

## Running the notebook

```bash
git clone https://github.com/josephforson285/svd-and-automatic-differentiation.git
cd svd-and-automatic-differentiation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook svd_autodiff_optimisation.ipynb
```

Run the cells in order. To try your own picture, change `img_path` in the first code cell.

## Author

Joseph Forson
