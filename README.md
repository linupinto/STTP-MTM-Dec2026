# STTP-MTM-Dec2026
Lecture Notes, PPT's and related videos of the Short-term training programme on "From Matrices to Models" Algorithmic Foundations of Neural Networks and Optimization conducted on 07-11, December 2026 at the Department of Mathematics, Cochin University of Science and Technology, Kochi-22, Keralam, India.

# From Matrices to Models: Algorithmic Foundations of Neural Networks and Optimization

Short-Term Training Programme · Day 1–5 · Lecture notes by **Dr. Linu Pinto** and **Dr. Savitha K N**

## Day 1 - Lecture notes by **Dr. Linu Pinto**

These materials connect linear algebra to neural networks: a system of equations becomes a neuron, finding the best weights becomes walking down an error surface, and an activation function bends that neuron's plane into a curved surface.

### Contents

| File | Description |
|---|---|
| [Session1.pdf](Session1.pdf) | Session 1: from Ax = y to the perceptron, and measuring its error |
| [Session2.pdf](Session2.pdf) | Session 2: the error surface, loss functions and the Taylor series |
| [Session3.pdf](Session3.pdf) | Session 3: the geometry of gradient descent, step by step |
| [Session4.pdf](Session4.pdf) | Session 4: activation functions (sigmoid, tanh, ReLU) and their gradients |
| [gradient_descent_bank_loss.mp4](gradient_descent_bank_loss.mp4) | Video (19 s, no sound): gradient descent on the bank's loss surface, with the 3-D surface on the left and the contours on the right |

### Topics

**Session 1: From Ax = y to the perceptron**
- The column picture: Ax = y is solvable exactly when y lies in Col(A)
- A neuron as the same system, Xw + b = y
- Least squares as a perpendicular projection; the normal equations

**Session 2: The error surface and the Taylor series**
- Loss functions: squared, absolute, Huber, log-cosh, cross-entropy
- Gradient descent as a walk downhill along tangent planes
- The Taylor series, the gradient and the Hessian

**Session 3: The geometry of gradient descent**
- Truncating the Taylor series at first order: the change in loss as the dot product ∇L · Δw
- The geometry of the dot product (projection, sign decided by the angle) and why −∇L is the steepest descent direction
- The learning rate η: why the step must be small, and how a step that is too large makes the loss go up
- The update rule w⁽ᵏ⁾ = w⁽ᵏ⁻¹⁾ − η ∇L(w⁽ᵏ⁻¹⁾): three epochs by hand, then 100 epochs on the banking data (loss 8.38 → 0.0343)
- The perceptron without activation drawn in 3-D: three planes meeting at a point in weight space, and one plane through the customers in data space

**Session 4: Activation functions and their gradients**
- The sigmoid: the plane bent into an S-shaped sheet with outputs in (0, 1); solving with the logit and soft targets
- The perceptron with and without activation: bounded outputs, saturation of extremes, and why non-linearity makes depth useful
## Day 2 - Lecture notes by **Dr. Savitha K N**


## Day 3 - Lecture notes by **Dr. Linu Pinto**


## Day 4 - Lecture notes by **Dr. Savitha K N**


## Day 5 - Lecture notes by **Dr. Linu Pinto**


## License

© 2026 Dr. Linu Pinto and Dr. Savitha K N. Licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may share and adapt this material with credit, but not for commercial purposes. See [LICENSE](LICENSE).
