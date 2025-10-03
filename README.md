# Toric Degenerator

Compute and visualize toric degenerations of homogeneous polynomials.

## Overview

This is an app called Toric Degenerator which does the following. Given a homogeneous polynomial f(x,y,z) with real coefficients, and a choice of matching field, I want to compute the toric degeneration of the polynomial (i.e. a new polynomial F(x,y,z,t)) and I want to make an interface that can display the toric degeneration.

## Features

- **Polynomial Input**: Enter custom homogeneous polynomials or select from examples (Fermat Cubic, Klein Quartic, etc.)
- **Matching Fields**: Choose from tropical, lexicographic, or graded lexicographic ordering
- **Toric Degeneration Computation**: Automatically compute F(x,y,z,t) with weighted monomials
- **Interactive Visualizations**:
  - Newton polytope (3D scatter plot of exponent vectors)
  - Zero set contour plots in affine coordinates
  - Animated degeneration showing evolution from t=1 to t=0
- **Mathematical Details**: View monomials, weights, and polynomial properties

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## Project Structure

```
toric-degenerator/
├── app.py                 # Main Streamlit application
├── toric_core.py          # Core toric degeneration computation
├── polynomial_utils.py    # Polynomial parsing and validation
├── visualization.py       # Plotly visualization functions
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Example Polynomials

- **Fermat Cubic**: `x**3 + y**3 + z**3`
- **Clebsch Cubic**: `x**3 + y**3 + z**3 - (x + y + z)**3`
- **Klein Quartic**: `x**3*y + y**3*z + z**3*x`
- **Quadric**: `x**2 + y**2 - z**2`
- **Twisted Cubic**: `x**3 + y**2*z + z**3`

## Technologies

- **Python 3.x**
- **SymPy**: Symbolic mathematics and polynomial manipulation
- **Streamlit**: Interactive web interface
- **Plotly**: 3D visualizations and animations
- **NumPy**: Numerical computations

## Mathematical Background

A **toric degeneration** is a family of algebraic varieties F(x,y,z,t) where:
- F(x,y,z,1) equals the original polynomial f(x,y,z)
- F(x,y,z,0) is the initial form (a degenerate polynomial with special structure)

The construction uses weights assigned to each monomial based on the chosen matching field, creating a one-parameter family that connects the original variety to a simpler toric variety.
