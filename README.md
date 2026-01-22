# Linear Regression from Scratch
**A Deep Dive into Optimization and Basic Foundations of Machine Learning**

## The Motivation
I wanted to be the developer who understands the gears. I built this project to master the mathematical core of Linear Regression. No black boxes—just **NumPy**, linear algebra, and a passion for understanding how machines actually learn. I am inclined to believe that this actually helps me cover the basic foundations of machine learning completely.

For me, this isn't just about fitting a line; it's about building a modular, efficient, and scalable system that bridges the gap between theoretical math and production-ready code.



## Technical Architecture
I designed this project with a modular "engine-first" approach, ensuring each component is decoupled and testable.

### 1. Dual-Optimization Core
My implementation doesn't rely on a single method. I built two distinct mathematical solvers:
* **Gradient Descent:** An iterative optimizer using vectorized partial derivatives. I focused on making the weight updates efficient through NumPy matrix operations.
* **Normal Equation:** An analytical solution using the closed-form equation: $\theta = (X^T X)^{-1} X^T y$. It provides a mathematically "perfect" solution instantly for datasets that fit in memory.

### 2. The "Smart" Trainer
I developed a `Trainer` class that acts as the brain of the project. It uses a heuristic to decide the best path:
* **Small Data?** Use the Normal Equation for speed and precision.
* **Large Data?** Switch to Gradient Descent for memory efficiency and scalability.

### 3. Preprocessing Pipeline
I learned that high-performance models are built on high-quality data. My `preprocessing.py` handles:
* **Z-Score Normalization:** Critical for preventing gradient explosion.
* **Data Integrity:** Automated handling of missing values and duplicates.

## 📂 Project Structure
```bash
├── data/               # Preprocessing logic & CSV datasets
├── src/                # The "Engine Room"
│   ├── LinearModel.py  # Forward pass (X @ W + B)
│   ├── GD.py           # The Math: Gradient Descent & Normal Eq
│   ├── MSE.py          # Loss Function: Mean Squared Error
│   └── Trainer.py      # The Orchestrator
├── Graphs/             # Visual proof of model convergence
└── Scenario_X.py       # Stress-testing the engine in different environments
```

## Experimental Scenarios

I stress-tested my library across three specific data environments:

* **Simple Linear:** Verifying convergence on clean, 1-feature data.

* **Noisy Data:** Proving the robustness of the Normal Equation against high-variance outliers.

* **Multivariate (3D):** Demonstrated that my vectorized math scales to N-dimensions by fitting a 3D regression plane.

## Key Takeaways

* **Vectorization > Loops:** Moving to matrix operations didn't just clean the code; it made it significantly faster.

* **The Power of First Principles:** Building this from scratch gave me a level of intuition that you simply can't get from high-level libraries.

* **Scalability Mindset:** Designing the Trainer taught me to think about computational cost vs. accuracy—a crucial trade-off in the AI industry.
