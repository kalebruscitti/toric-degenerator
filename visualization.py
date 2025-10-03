"""
Visualization module using Plotly for 3D plots and animations.
"""

import plotly.graph_objects as go
import numpy as np
from typing import List, Dict
import sympy as sp


def create_newton_polytope_plot(exponents: np.ndarray) -> go.Figure:
    """
    Create a 3D scatter plot of the Newton polytope (exponent vectors).

    Args:
        exponents: Array of shape (n, 3) containing exponent vectors

    Returns:
        Plotly figure
    """
    if len(exponents) == 0:
        fig = go.Figure()
        fig.update_layout(title="Newton Polytope (No data)")
        return fig

    fig = go.Figure(data=[go.Scatter3d(
        x=exponents[:, 0],
        y=exponents[:, 1],
        z=exponents[:, 2],
        mode='markers+text',
        marker=dict(
            size=8,
            color='red',
            symbol='diamond'
        ),
        text=[f"({int(e[0])},{int(e[1])},{int(e[2])})" for e in exponents],
        textposition="top center",
        name="Exponent vectors"
    )])

    fig.update_layout(
        title="Newton Polytope",
        scene=dict(
            xaxis_title="x exponent",
            yaxis_title="y exponent",
            zaxis_title="z exponent",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        showlegend=True,
        height=600
    )

    return fig


def create_zero_set_plot(poly_expr, t_value: float = 1.0, resolution: int = 30) -> go.Figure:
    """
    Create a 3D surface plot of the zero set of the polynomial.
    For projective varieties, we plot the affine chart z=1.

    Args:
        poly_expr: SymPy expression
        t_value: Value of parameter t
        resolution: Grid resolution

    Returns:
        Plotly figure
    """
    x_sym, y_sym, z_sym, t_sym = sp.symbols('x y z t')

    # Set z = 1 (affine chart) and substitute t value
    poly_affine = poly_expr.subs([(z_sym, 1), (t_sym, t_value)])

    # Create grid
    x_range = np.linspace(-2, 2, resolution)
    y_range = np.linspace(-2, 2, resolution)
    X, Y = np.meshgrid(x_range, y_range)

    # Evaluate polynomial on grid
    try:
        poly_func = sp.lambdify((x_sym, y_sym), poly_affine, 'numpy')
        Z = poly_func(X, Y)

        # Create contour plot at zero level
        fig = go.Figure(data=[go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale='Viridis',
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor="red",
                    project=dict(z=True)
                )
            )
        )])

        fig.update_layout(
            title=f"Polynomial Surface (z=1, t={t_value})",
            scene=dict(
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="f(x,y,1)",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            height=600
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"Error creating plot: {str(e)}")
        return fig


def create_contour_plot(poly_expr, t_value: float = 1.0, resolution: int = 200) -> go.Figure:
    """
    Create a 2D contour plot of the polynomial at z=1.

    Args:
        poly_expr: SymPy expression
        t_value: Value of parameter t
        resolution: Grid resolution

    Returns:
        Plotly figure
    """
    x_sym, y_sym, z_sym, t_sym = sp.symbols('x y z t')

    # Set z = 1 (affine chart) and substitute t value
    poly_affine = poly_expr.subs([(z_sym, 1), (t_sym, t_value)])

    # Create grid
    x_range = np.linspace(-3, 3, resolution)
    y_range = np.linspace(-3, 3, resolution)
    X, Y = np.meshgrid(x_range, y_range)

    try:
        poly_func = sp.lambdify((x_sym, y_sym), poly_affine, 'numpy')
        Z = poly_func(X, Y)

        fig = go.Figure(data=go.Contour(
            x=x_range,
            y=y_range,
            z=Z,
            colorscale='RdBu',
            contours=dict(
                start=-10,
                end=10,
                size=0.5,
                showlabels=True
            ),
            line=dict(width=1),
            contours_coloring='lines'
        ))

        # Add zero contour in bold
        fig.add_trace(go.Contour(
            x=x_range,
            y=y_range,
            z=Z,
            contours=dict(
                start=0,
                end=0,
                size=1,
                coloring='none'
            ),
            line=dict(width=3, color='black'),
            showscale=False,
            name='Zero set'
        ))

        fig.update_layout(
            title=f"Zero Set Contour (z=1, t={t_value})",
            xaxis_title="x",
            yaxis_title="y",
            height=600,
            width=600
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"Error creating plot: {str(e)}")
        return fig


def create_degeneration_animation(poly_expr, t_values: List[float], resolution: int = 150) -> go.Figure:
    """
    Create an animated contour plot showing the degeneration as t varies.

    Args:
        poly_expr: SymPy expression with parameter t
        t_values: List of t values to animate through
        resolution: Grid resolution

    Returns:
        Plotly figure with animation
    """
    x_sym, y_sym, z_sym, t_sym = sp.symbols('x y z t')

    # Set z = 1 (affine chart)
    poly_affine = poly_expr.subs(z_sym, 1)

    # Create grid
    x_range = np.linspace(-3, 3, resolution)
    y_range = np.linspace(-3, 3, resolution)
    X, Y = np.meshgrid(x_range, y_range)

    try:
        poly_func = sp.lambdify((x_sym, y_sym, t_sym), poly_affine, 'numpy')

        # Create frames for animation
        frames = []
        for t_val in t_values:
            Z = poly_func(X, Y, t_val)
            frame = go.Frame(
                data=[go.Contour(
                    x=x_range,
                    y=y_range,
                    z=Z,
                    colorscale='RdBu',
                    contours=dict(
                        start=-10,
                        end=10,
                        size=0.5
                    ),
                    line=dict(width=1),
                    contours_coloring='lines'
                )],
                name=f"t={t_val:.3f}"
            )
            frames.append(frame)

        # Initial frame
        Z0 = poly_func(X, Y, t_values[0])
        fig = go.Figure(
            data=[go.Contour(
                x=x_range,
                y=y_range,
                z=Z0,
                colorscale='RdBu',
                contours=dict(
                    start=-10,
                    end=10,
                    size=0.5
                ),
                line=dict(width=1),
                contours_coloring='lines'
            )],
            frames=frames
        )

        fig.update_layout(
            title="Toric Degeneration Animation",
            xaxis_title="x",
            yaxis_title="y",
            height=700,
            width=700,
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': 'Play',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 100, 'redraw': True},
                            'fromcurrent': True,
                            'transition': {'duration': 50}
                        }]
                    },
                    {
                        'label': 'Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    }
                ]
            }],
            sliders=[{
                'steps': [
                    {
                        'args': [[f"t={t:.3f}"], {
                            'frame': {'duration': 0, 'redraw': True},
                            'mode': 'immediate'
                        }],
                        'label': f"{t:.3f}",
                        'method': 'animate'
                    }
                    for t in t_values
                ],
                'active': 0,
                'y': 0,
                'len': 0.9,
                'x': 0.1,
                'xanchor': 'left',
                'yanchor': 'top'
            }]
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"Error creating animation: {str(e)}")
        return fig
