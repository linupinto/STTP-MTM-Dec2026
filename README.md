# From Matrices to Models
### Algorithmic Foundations of Neural Networks and Optimization

**Short-Term Training Programme (STTP) · 07–11 December 2026**
Department of Mathematics, Cochin University of Science and Technology (CUSAT), Kochi-22, Keralam, India

Lecture notes, slides, code and videos by **Dr. Linu Pinto** and **Dr. Savitha K N**

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

---

These materials build neural networks up from linear algebra. A system of equations becomes a neuron. Finding the best weights becomes walking down an error surface. An activation function bends the neuron's plane into a curved surface. Layers stacked together become a multilayer perceptron, and memory carried from one step to the next becomes a recurrent network. Each idea is worked by hand on a small example before it appears in code.

## Contents at a glance

| Day | Topic | Lecture notes | Code |
|---|---|---|---|
| 1 | From Ax = y to the perceptron, gradient descent, activation functions | [Sessions 1–4](notes/day1) | |
| 2 | Multilayer perceptron and backpropagation | [Sessions 5–6](notes/day2) | |
| 3 | MLPs in Python: Iris and house prices, in Keras and from scratch | [Line-by-line PDFs](#day-3--lecture-notes-by-dr-linu-pinto) | [Iris (Keras)](code/01_iris_keras), [House prices (Keras and NumPy)](code/02_house_price_keras), [Iris MLP from scratch (NumPy)](code/03_mlp_from_scratch) |
| 4 | Recurrent neural networks and backpropagation through time | [Sessions 7–8](notes/day4) | |
| 5 | RNNs in Python: tomorrow's temperature in Kochi, from scratch and in Keras | [Line-by-line PDFs](#day-5--lecture-notes-by-dr-linu-pinto) | [RNN weather (NumPy and Keras)](code/04_rnn_weather) |

## Repository layout

```
├── notes/
│   ├── day1/   Session_1–4.pdf, gradient_descent_bank_loss.mp4
│   ├── day2/   Session_5–6.pdf
│   └── day4/   Session_7–8.pdf
├── code/
│   ├── 01_iris_keras/          Day 3: MLP for Iris in Keras            + line-by-line PDF
│   ├── 02_house_price_keras/   Day 3: house prices, Keras and NumPy    + line-by-line PDFs + data
│   ├── 03_mlp_from_scratch/    Day 3: Iris MLP from scratch, NumPy     + line-by-line PDF
│   └── 04_rnn_weather/         Day 5: RNN, NumPy and Keras             + line-by-line PDFs + data
├── requirements.txt
└── LICENSE
```

Each code folder contains the script, the PDF that explains it line by line, and any data file it reads.

---

## Day 1 · Lecture notes by Dr. Linu Pinto

| File | Description |
|---|---|
| [Session_1.pdf](notes/day1/Session_1.pdf) | Session 1: from Ax = y to the perceptron, and measuring its error |
| [Session_2.pdf](notes/day1/Session_2.pdf) | Session 2: the error surface, loss functions and the Taylor series |
| [Session_3.pdf](notes/day1/Session_3.pdf) | Session 3: the geometry of gradient descent, step by step |
| [Session_4.pdf](notes/day1/Session_4.pdf) | Session 4: activation functions (sigmoid, tanh, ReLU) and their gradients |
| [gradient_descent_bank_loss.mp4](notes/day1/gradient_descent_bank_loss.mp4) | Video (19 s, no sound): gradient descent on the bank's loss surface, with the 3-D surface on the left and the contours on the right |

<details>
<summary><b>Topics covered</b></summary>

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

</details>

## Day 2 · Lecture notes by Dr. Savitha K N

Day 2 builds a complete multilayer perceptron from the neuron of Day 1. Session 5 follows one bank customer through every layer of a small network. Session 6 derives backpropagation, the chain rule that lets the network learn all its weights, first for one sample and then for a batch.

| File | Description |
|---|---|
| [Session_5.pdf](notes/day2/Session_5.pdf) | Session 5: neural network architecture: layers, weights, biases and activation functions, explained through one bank customer |
| [Session_6.pdf](notes/day2/Session_6.pdf) | Session 6: backpropagation in a multilayer perceptron, for one sample and for a batch of m samples, extended to any depth |

<details>
<summary><b>Topics covered</b></summary>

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

</details>

## Day 3 · Lecture notes by Dr. Linu Pinto

Day 3 turns the multilayer perceptron of Days 1 and 2 into working Python programs. Each program comes with a PDF that explains it line by line and links every step back to the idea from the lectures: scaling the inputs, weight matrices, activation functions, the loss and gradient descent. Each problem is solved twice: once in Keras, and once from scratch in NumPy, so nothing is hidden and the two versions can be compared.

*The Python programs and their line-by-line notes were prepared with the help of [Claude](https://claude.ai) (Anthropic).*

| Program | What it does | Line-by-line notes | Data |
|---|---|---|---|
| [iris_simple_keras.py](code/01_iris_keras/iris_simple_keras.py) | Classifies the three Iris species from four flower measurements with a 4–10–3 MLP (ReLU hidden layer, softmax output) | [Iris_Keras.pdf](code/01_iris_keras/Iris_Keras.pdf) | Iris (loaded from scikit-learn) |
| [house_price_keras.py](code/02_house_price_keras/house_price_keras.py) | Predicts house prices (in lakh) from 10 features with a 10–16–8–1 regression network | [House_Keras.pdf](code/02_house_price_keras/House_Keras.pdf) | [house_prices.csv](code/02_house_price_keras/house_prices.csv) |
| [house_mlp_general.py](code/02_house_price_keras/house_mlp_general.py) | The house-price MLP from scratch with pandas and NumPy: any number of sigmoid hidden layers (set in `layer_sizes`), linear output, backpropagation and full-batch gradient descent; reports RMSE, MAE and R² and plots the training loss and predicted vs actual prices | [House_Scratch.pdf](code/02_house_price_keras/House_Scratch.pdf) | [house_prices.csv](code/02_house_price_keras/house_prices.csv) |
| [iris_mlp_scratch_sigmoid.py](code/03_mlp_from_scratch/iris_mlp_scratch_sigmoid.py) | The Iris MLP in NumPy only: forward pass, backpropagation and full-batch gradient descent for any number of layers, with one sigmoid output | [Iris_Scratch.pdf](code/03_mlp_from_scratch/Iris_Scratch.pdf) | Iris (loaded from scikit-learn) |

## Day 4 · Lecture notes by Dr. Savitha K N

Day 4 gives the network a memory. Using the weather of the last three days, a small recurrent network predicts tomorrow's temperature, and every number is followed through it: forward in Session 7, then backward in Session 8.

| File | Description |
|---|---|
| [Session_7.pdf](notes/day4/Session_7.pdf) | Session 7: recurrent neural networks: memory and the forward pass, explained through three days of weather |
| [Session_8.pdf](notes/day4/Session_8.pdf) | Session 8: backpropagation through time (BPTT), with the same three days of weather |

<details>
<summary><b>Topics covered</b></summary>

**Session 7: Memory and the forward pass**
- Why order matters, and why an MLP cannot remember what came before
- The recurrent idea: a hidden state hₜ that carries memory from one day to the next
- Inside one time step: aₜ = xₜWₓₕ + hₜ₋₁Wₕₕ + bₕ, hₜ = tanh(aₜ)
- The unrolled network: the same weights Wₓₕ, Wₕₕ, bₕ reused every day; Wₕᵧ, bᵧ used once at the end
- Worked example: three days of temperature and humidity through a 2-unit RNN (13 parameters) to a prediction for Day 4
- The loss, and the question that leads to Session 8

**Session 8: Backpropagation through time**
- The question: the RNN predicted 32.0 °C but Day 4 was 33 °C; how should each of the 13 weights change?
- Errors flowing back through the days, t = 3 → 1: multiply by a transposed weight matrix, then by the tanh slope
- Shared weights: one gradient term for every day the weight was used, summed
- From one sequence to a batch of m sequences stacked as rows, with shape checks
- Vanishing gradients: tanh slopes are at most 1, so the signal from early days shrinks
- All the BPTT formulas at once

</details>

## Day 5 · Lecture notes by Dr. Linu Pinto

Day 5 turns the recurrent network of Day 4 into Python. Both programs predict tomorrow's temperature in Kochi from the temperature and humidity of the last three days, using the same model as Sessions 7 and 8: Aₜ = XₜWₓₕ + Hₜ₋₁Wₕₕ + bₕ, Hₜ = tanh(Aₜ), Ŷ = H_T Wₕᵧ + bᵧ. The first program writes the forward pass and backpropagation through time by hand in NumPy; the second builds the same network with a Keras `SimpleRNN` layer, so the two can be compared number by number.

*The Python programs and their line-by-line notes were prepared with the help of [Claude](https://claude.ai) (Anthropic).*

| Program | What it does | Line-by-line notes | Data |
|---|---|---|---|
| [rnn_scratch.py](code/04_rnn_weather/rnn_scratch.py) | A vanilla RNN in NumPy only: forward pass, BPTT and full-batch gradient descent | [RNN_Scratch.pdf](code/04_rnn_weather/RNN_Scratch.pdf) | [kochi_weather.csv](code/04_rnn_weather/kochi_weather.csv) |
| [rnn_keras.py](code/04_rnn_weather/rnn_keras.py) | The same RNN in TensorFlow / Keras: `SimpleRNN(2, "tanh")` followed by `Dense(1)`, 13 parameters | [RNN_Keras.pdf](code/04_rnn_weather/RNN_Keras.pdf) | [kochi_weather.csv](code/04_rnn_weather/kochi_weather.csv) |

`kochi_weather.csv` holds daily temperature (°C) and humidity (%) for Kochi.

---

## Code

All the programs from Days 3 and 5 in one place. Every program comes with a PDF that walks through it line by line and links each step back to the lecture where the idea was introduced.

| Folder | Day | What it does | Line-by-line notes |
|---|---|---|---|
| [01_iris_keras](code/01_iris_keras) | 3 | Classifies the three Iris species with a 4–10–3 MLP (ReLU hidden layer, softmax output) in Keras | [PDF](code/01_iris_keras/Iris_Keras.pdf) |
| [02_house_price_keras](code/02_house_price_keras) | 3 | Predicts house prices (in lakh) from 10 features: with a 10–16–8–1 network in Keras (`house_price_keras.py`), and from scratch in NumPy with any number of layers (`house_mlp_general.py`) | [Keras PDF](code/02_house_price_keras/House_Keras.pdf), [NumPy PDF](code/02_house_price_keras/House_Scratch.pdf) |
| [03_mlp_from_scratch](code/03_mlp_from_scratch) | 3 | An MLP for Iris written in NumPy only: forward pass, backpropagation and gradient descent, any number of layers | [PDF](code/03_mlp_from_scratch/Iris_Scratch.pdf) |
| [04_rnn_weather](code/04_rnn_weather) | 5 | Predicts tomorrow's temperature in Kochi from the last three days, with a vanilla RNN written in NumPy (`rnn_scratch.py`) and the same model in Keras (`rnn_keras.py`) | [NumPy PDF](code/04_rnn_weather/RNN_Scratch.pdf), [Keras PDF](code/04_rnn_weather/RNN_Keras.pdf) |

### Running the code

You need Python 3.9 or later.

```bash
git clone https://github.com/linupinto/STTP-MTM-Dec2026.git
cd STTP-MTM-Dec2026
pip install -r requirements.txt

# run a script from inside its own folder, so it can find its data file
cd code/04_rnn_weather
python rnn_scratch.py
```

The NumPy programs (`house_mlp_general.py`, `iris_mlp_scratch_sigmoid.py`, `rnn_scratch.py`) need only NumPy, pandas, scikit-learn and matplotlib. The Keras programs also need TensorFlow. You can also upload a script and its data file to [Google Colab](https://colab.research.google.com/), which has all of these installed already.

---

## Acknowledgements

The Python programs in [`code/`](code) (Days 3 and 5) and their line-by-line PDF notes were prepared with the help of [Claude](https://claude.ai), an AI assistant by Anthropic. The authors reviewed the programs and notes and take responsibility for their content.

## How to cite

If you use these materials in your teaching or research, please cite them as:

> Linu Pinto and Savitha K N, *From Matrices to Models: Algorithmic Foundations of Neural Networks and Optimization*, lecture notes, Short-Term Training Programme, Department of Mathematics, Cochin University of Science and Technology, December 2026. https://github.com/linupinto/STTP-MTM-Dec2026

## License

© 2026 Dr. Linu Pinto and Dr. Savitha K N. Licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may share and adapt this material with credit, but not for commercial purposes. See [LICENSE](LICENSE).
