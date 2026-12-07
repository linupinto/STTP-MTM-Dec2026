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
- Tanh as a zero-centred sigmoid, tanh z = 2σ(2z) − 1
- ReLU: equations become inequalities, the solution set becomes a ray, and the plane is folded along a line
- Gradients through the chain rule; subgradients at ReLU's corner
- Training curves on the bank, and the dying-ReLU problem
- Merits and demerits of each activation, with common remedies (Leaky ReLU, initialisation, batch normalisation)

## Day 2 - Lecture notes by **Dr. Savitha K N**

Day 2 builds a complete multilayer perceptron from the neuron of Day 1. Session 5 follows one bank customer through every layer of a small network. Session 6 derives backpropagation, the chain rule that lets the network learn all its weights, first for one sample and then for a batch.

### Contents

| File | Description |
|---|---|
| [Session5.pdf](Session5.pdf) | Session 5: neural network architecture: layers, weights, biases and activation functions, explained through one bank customer |
| [Session6.pdf](Session6.pdf) | Session 6: backpropagation in a multilayer perceptron, for one sample and for a batch of m samples, extended to any depth |

### Topics

**Session 5: Neural network architecture**
- What a neural network and a multilayer perceptron (MLP) are; learning rules from examples instead of writing them by hand
- The loan-approval problem: four past customers described by income, existing loan and repayment history
- A 3–2–1 MLP: input, hidden and output layers, and what each one does
- The input layer: turning features into numbers, and why inputs are scaled
- Weights and biases: the naming rule wⱼₖ, weight matrices and their shapes, and the bias as a threshold that shifts the line
- The hidden layer in matrix form, z⁽¹⁾ = xW⁽¹⁾ + b⁽¹⁾, with each hidden neuron acting as a new feature
- Activation functions: step, sigmoid, tanh and ReLU, and why without them stacked layers collapse to one linear map
- The output layer: sigmoid for yes/no, identity for amounts, softmax for several classes
- The full forward pass for customers A (ŷ = 0.82, approve) and B (ŷ = 0.27, reject); counting parameters
- How the network learns: random start, loss, gradient descent, and the question of hidden-layer gradients that leads to backpropagation

**Session 6: Backpropagation in an MLP**
- Regression with a linear output and squared-error loss on a 2–2–1 network
- Forward pass for one sample with every matrix written out and every shape checked
- The chain rule as a computational graph: values flow forward, errors flow backward
- Output delta δZ⁽²⁾ = ŷ − y, gradients δW = (layer input)ᵀ δZ, and hidden deltas δZ⁽¹⁾ = δZ⁽²⁾W⁽²⁾ᵀ ⊙ σ′(Z⁽¹⁾)
- From one sample to a batch of m samples: why gradients of shared weights sum over rows, and where the 1/m factor goes
- Going deeper: a 2–2–3–1 network, then the general forward and backward pass for K layers
- An output activation g adds a single factor g′(Z⁽ᴷ⁾) to the output delta
- NumPy implementations for one and two hidden layers, checked against finite differences
- Shape checks and seven tricks for remembering the backward pass

## Day 3 - Lecture notes by **Dr. Linu Pinto**


## Day 4 - Lecture notes by **Dr. Savitha K N**


## Day 5 - Lecture notes by **Dr. Linu Pinto**


## License

© 2026 Dr. Linu Pinto and Dr. Savitha K N. Licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may share and adapt this material with credit, but not for commercial purposes. See [LICENSE](LICENSE).
