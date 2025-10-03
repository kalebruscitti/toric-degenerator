"""
Visualization module using Plotly for 3D plots and animations.
"""

import plotly.graph_objects as go
import numpy as np
from typing import List, Dict, Tuple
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


def create_family_3d_plot(poly_expr, t_range: Tuple[float, float] = (0, 1),
                          resolution: int = 50) -> go.Figure:
    """
    Create a 3D plot showing the zero locus of the family F(x,y,z,t) in (x,y,t) space.

    Args:
        poly_expr: SymPy expression with parameter t
        t_range: Tuple of (t_min, t_max) for the parameter range
        resolution: Grid resolution

    Returns:
        Plotly 3D figure showing the vanishing locus
    """
    x_sym, y_sym, z_sym, t_sym = sp.symbols('x y z t')

    # Set z = 1 (affine chart)
    poly_affine = poly_expr.subs(z_sym, 1)

    # Create grid in (x, y, t) space
    x_range = np.linspace(-3, 3, resolution)
    y_range = np.linspace(-3, 3, resolution)
    t_vals = np.linspace(t_range[0], t_range[1], resolution)

    try:
        poly_func = sp.lambdify((x_sym, y_sym, t_sym), poly_affine, 'numpy')

        # Collect points on the zero locus for each t value
        surfaces = []

        for t_val in t_vals:
            X, Y = np.meshgrid(x_range, y_range)
            Z = poly_func(X, Y, t_val)

            # Create isosurface at Z=0 for this t value
            # We'll use a contour approach: find where Z crosses zero
            surfaces.append(go.Isosurface(
                x=X.flatten(),
                y=Y.flatten(),
                z=np.full_like(X.flatten(), t_val),
                value=Z.flatten(),
                isomin=0,
                isomax=0,
                surface_count=1,
                colorscale='Viridis',
                showscale=False,
                caps=dict(x_show=False, y_show=False, z_show=False),
                opacity=0.3
            ))

        # Alternative approach: use multiple contour traces stacked in t
        fig = go.Figure()

        # For each t value, draw the zero contour as a curve in 3D
        for i, t_val in enumerate(t_vals):
            X, Y = np.meshgrid(x_range, y_range)
            Z = poly_func(X, Y, t_val)

            # Find zero contour
            contour_data = go.Contour(
                x=x_range,
                y=y_range,
                z=Z,
                contours=dict(
                    start=0,
                    end=0,
                    size=1
                ),
                line=dict(width=2),
                showscale=False
            )

            # Convert to 3D by setting z coordinate to t_val
            # Use a scatter3d trace to show the zero level curves
            # Extract zero level set points
            from skimage import measure

            # Find contours at zero level
            if np.min(Z) < 0 < np.max(Z):
                contours = measure.find_contours(Z, 0)

                for contour in contours:
                    # Scale contour indices to actual x, y coordinates
                    contour_x = np.interp(contour[:, 1], np.arange(len(x_range)), x_range)
                    contour_y = np.interp(contour[:, 0], np.arange(len(y_range)), y_range)
                    contour_t = np.full_like(contour_x, t_val)

                    fig.add_trace(go.Scatter3d(
                        x=contour_x,
                        y=contour_y,
                        z=contour_t,
                        mode='lines',
                        line=dict(color='lime', width=3),
                        showlegend=False,
                        hovertemplate='x: %{x:.2f}<br>y: %{y:.2f}<br>t: %{z:.2f}'
                    ))

        fig.update_layout(
            title=f"Zero Locus in (x,y,t) Space (z=1)",
            scene=dict(
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="t",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                ),
                bgcolor='#0a0e1a',
                xaxis=dict(gridcolor='#00ff41', color='#00ff41'),
                yaxis=dict(gridcolor='#00ff41', color='#00ff41'),
                zaxis=dict(gridcolor='#00ff41', color='#00ff41')
            ),
            paper_bgcolor='#0a0e1a',
            plot_bgcolor='#0a0e1a',
            font=dict(color='#00ff41', family='Fira Code, monospace'),
            height=700
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.update_layout(
            title=f"Error creating 3D family plot: {str(e)}",
            paper_bgcolor='#0a0e1a',
            plot_bgcolor='#0a0e1a',
            font=dict(color='#00ff41', family='Fira Code, monospace')
        )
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
                data=[
                    # Background contours
                    go.Contour(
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
                        contours_coloring='lines',
                        showscale=True
                    ),
                    # Zero locus as bold black line
                    go.Contour(
                        x=x_range,
                        y=y_range,
                        z=Z,
                        contours=dict(
                            start=0,
                            end=0,
                            size=1,
                            coloring='none'
                        ),
                        line=dict(width=4, color='black'),
                        showscale=False,
                        name='Zero set'
                    )
                ],
                name=f"t={t_val:.3f}"
            )
            frames.append(frame)

        # Initial frame
        Z0 = poly_func(X, Y, t_values[0])
        fig = go.Figure(
            data=[
                # Background contours
                go.Contour(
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
                    contours_coloring='lines',
                    showscale=True
                ),
                # Zero locus as bold black line
                go.Contour(
                    x=x_range,
                    y=y_range,
                    z=Z0,
                    contours=dict(
                        start=0,
                        end=0,
                        size=1,
                        coloring='none'
                    ),
                    line=dict(width=4, color='black'),
                    showscale=False,
                    name='Zero set'
                )
            ],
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
