"""
Streamlit application for Toric Degenerator.
"""

import streamlit as st
import numpy as np
import sympy as sp
from toric_core import ToricDegenerator
from polynomial_utils import (
    validate_polynomial,
    is_homogeneous,
    get_polynomial_degree,
    EXAMPLE_POLYNOMIALS,
    get_example_polynomial
)
from visualization import (
    create_newton_polytope_plot,
    create_zero_set_plot,
    create_contour_plot,
    create_degeneration_animation,
    create_family_3d_plot
)


def to_latex(expr):
    """Convert SymPy expression to proper LaTeX."""
    return sp.latex(expr)


def main():
    st.set_page_config(
        page_title="Toric Degenerator",
        page_icon="🔺",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Initialize session state
    if 'computed' not in st.session_state:
        st.session_state.computed = False
    if 'degenerator' not in st.session_state:
        st.session_state.degenerator = None
    if 'degeneration' not in st.session_state:
        st.session_state.degeneration = None
    if 'info' not in st.session_state:
        st.session_state.info = None

    st.title("🔺 Toric Degenerator")
    st.markdown("""
    Compute and visualize toric degenerations of homogeneous polynomials.

    Given a homogeneous polynomial f(x,y,z) with real coefficients and a matching field,
    this app computes the toric degeneration F(x,y,z,t) and displays the results.
    """)

    # Sidebar configuration
    st.sidebar.header("Configuration")

    # Example polynomial selector
    st.sidebar.subheader("Example Polynomials")
    example_choice = st.sidebar.selectbox(
        "Select an example:",
        ["Custom"] + list(EXAMPLE_POLYNOMIALS.keys())
    )

    # Polynomial input
    st.sidebar.subheader("Polynomial Input")

    if example_choice == "Custom":
        default_poly = "x**3 + y**3 + z**3"
    else:
        default_poly = get_example_polynomial(example_choice)

    poly_input = st.sidebar.text_area(
        "Enter homogeneous polynomial f(x,y,z):",
        value=default_poly,
        height=100,
        help="Use x, y, z as variables. Example: x**3 + y**3 + z**3"
    )

    # Matching field selection
    matching_field = st.sidebar.selectbox(
        "Matching field:",
        ["tropical", "lex", "graded_lex", "custom"],
        help="Choose the method for computing toric weights"
    )

    # Custom weight vector input
    weight_vector = None
    if matching_field == "custom":
        st.sidebar.markdown("**Custom Weight Vector**")
        st.sidebar.write("Enter weights for (x, y, z) coordinates")

        col_x, col_y, col_z = st.sidebar.columns(3)
        with col_x:
            w_x = st.number_input("w_x", value=1.0, step=0.1, format="%.2f", key="weight_x")
        with col_y:
            w_y = st.number_input("w_y", value=1.0, step=0.1, format="%.2f", key="weight_y")
        with col_z:
            w_z = st.number_input("w_z", value=1.0, step=0.1, format="%.2f", key="weight_z")

        weight_vector = (w_x, w_y, w_z)
        st.sidebar.write(f"Weight vector: ({w_x}, {w_y}, {w_z})")
        st.sidebar.caption("For monomial x^i·y^j·z^k, weight = i·w_x + j·w_y + k·w_z")

    # Visualization settings
    st.sidebar.subheader("Visualization Settings")
    resolution = st.sidebar.slider("Plot resolution:", 30, 200, 100)
    show_animation = st.sidebar.checkbox("Show degeneration animation", value=True)

    # Validate polynomial in sidebar
    is_valid, error_msg = validate_polynomial(poly_input)

    if not is_valid:
        st.sidebar.error(f"❌ Invalid polynomial")
        st.sidebar.write(error_msg)

    # Compute toric degeneration
    if st.sidebar.button("🚀 Compute Degeneration", type="primary", disabled=not is_valid):
        with st.spinner("Computing toric degeneration..."):
            try:
                # Handle custom weight vector
                if matching_field == "custom":
                    # Create weight function from weight vector
                    def weight_vector_func(m):
                        exp = m['exponents']
                        return exp[0] * weight_vector[0] + exp[1] * weight_vector[1] + exp[2] * weight_vector[2]

                    st.session_state.degenerator = ToricDegenerator(
                        poly_input,
                        "custom",
                        custom_weight_function=weight_vector_func
                    )
                else:
                    st.session_state.degenerator = ToricDegenerator(poly_input, matching_field)

                st.session_state.info = st.session_state.degenerator.get_info()
                st.session_state.degeneration = st.session_state.degenerator.compute_toric_degeneration()
                st.session_state.computed = True

                # Display success message
                st.success("✅ Toric degeneration computed successfully!")

            except Exception as e:
                st.error(f"❌ Error computing degeneration: {str(e)}")
                st.exception(e)
                st.session_state.computed = False

    # Display results - always show tabs, but with empty plots if not computed
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Degeneration",
        "🔢 Details",
        "📐 Newton Polytope",
        "📈 Zero Set",
        "🔺 3D Family",
        "🎬 Animation"
    ])

    if st.session_state.computed:
        degenerator = st.session_state.degenerator
        info = st.session_state.info
        degeneration = st.session_state.degeneration

        with tab1:
            st.subheader("Toric Degeneration F(x,y,z,t)")
            st.latex(f"F(x,y,z,t) = {to_latex(info['degeneration'])}")

            st.subheader("Initial Form (t=0)")
            st.latex(f"F(x,y,z,0) = {to_latex(info['initial_form'])}")

            # Parameter slider
            t_value = st.slider(
                "Parameter t:",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
                step=0.01,
                help="Slide to see the degeneration at different t values"
            )

            evaluated = degenerator.evaluate_at_t(degeneration, t_value)
            st.subheader(f"F(x,y,z,{t_value})")
            st.latex(to_latex(evaluated))

        with tab2:
            st.subheader("Polynomial Information")

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Number of monomials", info['num_monomials'])
                st.metric("Homogeneous", "Yes" if info['is_homogeneous'] else "No")
            with col_b:
                st.metric("Matching field", info['matching_field'])

            st.subheader("Monomials and Weights")
            monomial_data = []
            for m in info['monomials']:
                exp = m['exponents']
                weight = info['weights'].get(exp, 0)
                monomial_data.append({
                    'Term': str(m['term']),
                    'Coefficient': m['coefficient'],
                    'Exponents': f"({exp[0]}, {exp[1]}, {exp[2]})",
                    'Weight': f"{weight:.3f}"
                })

            st.dataframe(monomial_data, use_container_width=True)

        with tab3:
            st.subheader("Newton Polytope")
            st.write("The Newton polytope is the convex hull of the exponent vectors.")

            newton_polytope = np.array(info['newton_polytope'])
            fig_polytope = create_newton_polytope_plot(newton_polytope)
            st.plotly_chart(fig_polytope, use_container_width=True)

        with tab4:
            st.subheader("Zero Set Visualization")
            st.write("Contour plot of the zero set in the affine chart z=1")

            t_vis = st.slider(
                "t value for visualization:",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
                step=0.05,
                key="t_vis"
            )

            fig_contour = create_contour_plot(degeneration, t_vis, resolution)
            st.plotly_chart(fig_contour, use_container_width=True)

        with tab5:
            st.subheader("3D Zero Locus Visualization")
            st.write("View the zero locus of the family in (x, y, t) space")

            col_a, col_b = st.columns(2)
            with col_a:
                t_min = st.slider(
                    "t range min:",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    step=0.05,
                    key="t_min_3d"
                )
            with col_b:
                t_max = st.slider(
                    "t range max:",
                    min_value=0.0,
                    max_value=1.0,
                    value=1.0,
                    step=0.05,
                    key="t_max_3d"
                )

            with st.spinner("Creating 3D zero locus plot..."):
                fig_3d_family = create_family_3d_plot(
                    degeneration,
                    t_range=(t_min, t_max),
                    resolution=resolution
                )
                st.plotly_chart(fig_3d_family, use_container_width=True)

        with tab6:
            if show_animation:
                st.subheader("Degeneration Animation")
                st.write("Watch how the zero set evolves as t varies from 1 to 0")

                n_frames = st.slider("Number of frames:", 10, 50, 20)
                t_values = np.linspace(1.0, 0.0, n_frames)

                with st.spinner("Creating animation..."):
                    fig_anim = create_degeneration_animation(
                        degeneration,
                        t_values.tolist(),
                        resolution=resolution
                    )
                    st.plotly_chart(fig_anim, use_container_width=True)
            else:
                st.info("Enable 'Show degeneration animation' in the sidebar to view animation")

    else:
        # Show empty plots before computation
        import plotly.graph_objects as go

        empty_fig = go.Figure()
        empty_fig.update_layout(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            annotations=[
                dict(
                    text="Configure polynomial and click 'Compute Degeneration' to see results",
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    font=dict(size=16, color="gray"),
                    x=0.5,
                    y=0.5
                )
            ],
            height=400
        )

        with tab1:
            st.subheader("Toric Degeneration")
            st.plotly_chart(empty_fig, use_container_width=True)

        with tab2:
            st.subheader("Polynomial Information")
            st.plotly_chart(empty_fig, use_container_width=True)

        with tab3:
            st.subheader("Newton Polytope")
            st.plotly_chart(empty_fig, use_container_width=True)

        with tab4:
            st.subheader("Zero Set Visualization")
            st.plotly_chart(empty_fig, use_container_width=True)

        with tab5:
            st.subheader("3D Family Visualization")
            st.plotly_chart(empty_fig, use_container_width=True)

        with tab6:
            st.subheader("Degeneration Animation")
            st.plotly_chart(empty_fig, use_container_width=True)

    # Information section
    with st.expander("ℹ️ About Toric Degenerations"):
        st.markdown("""
        ### What is a Toric Degeneration?

        A **toric degeneration** is a family of algebraic varieties that degenerates to a toric variety.
        Given a homogeneous polynomial f(x,y,z), we construct a one-parameter family F(x,y,z,t) such that:

        - F(x,y,z,1) = f(x,y,z) (the original polynomial)
        - F(x,y,z,0) = initial form (a simpler, "degenerate" polynomial)

        ### Matching Fields

        Different matching fields provide different methods for assigning weights to monomials:

        - **Tropical**: Uses logarithms of coefficients (tropical geometry)
        - **Lexicographic**: Orders monomials lexicographically
        - **Graded Lexicographic**: Orders by total degree, then lexicographically
        - **Custom**: Define a weight vector **(w_x, w_y, w_z) ∈ ℝ³**
          - For a monomial **x^i · y^j · z^k**, the weight is: **w = i·w_x + j·w_y + k·w_z**
          - This corresponds to a linear form on the exponent lattice
          - Examples:
            - **(1, 1, 1)**: Total degree (standard grading)
            - **(2, 1, 0)**: Weight x twice as much as y, ignore z
            - **(1, 0, 0)**: Only weight x-degree (lex-like in x direction)

        ### Newton Polytope

        The **Newton polytope** is the convex hull of the exponent vectors of the monomials.
        It encodes the combinatorial structure of the polynomial.
        """)

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("Built with ❤️ using Streamlit, SymPy, and Plotly")


if __name__ == "__main__":
    main()
