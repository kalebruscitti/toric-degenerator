"""
Utility functions for polynomial parsing and validation.
"""

import sympy as sp
from sympy import symbols, degree, Poly
from typing import Tuple, Optional


def validate_polynomial(poly_str: str) -> Tuple[bool, Optional[str]]:
    """
    Validate a polynomial string.

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not poly_str or poly_str.strip() == "":
        return False, "Polynomial string is empty"

    try:
        x, y, z = symbols('x y z')
        poly = sp.sympify(poly_str, locals={'x': x, 'y': y, 'z': z})

        # Check if it contains only x, y, z
        free_symbols = poly.free_symbols
        allowed_symbols = {x, y, z}

        if not free_symbols.issubset(allowed_symbols):
            extra = free_symbols - allowed_symbols
            return False, f"Polynomial contains invalid symbols: {extra}"

        # Check if it's a polynomial (not a rational function, etc.)
        try:
            Poly(poly, x, y, z)
        except Exception:
            return False, "Expression is not a valid polynomial"

        return True, None

    except Exception as e:
        return False, f"Failed to parse polynomial: {str(e)}"


def is_homogeneous(poly_str: str) -> bool:
    """Check if a polynomial is homogeneous."""
    try:
        x, y, z = symbols('x y z')
        poly = sp.sympify(poly_str, locals={'x': x, 'y': y, 'z': z})
        poly_obj = Poly(poly, x, y, z)

        degrees = set()
        for monom, _ in poly_obj.terms():
            degrees.add(sum(monom))

        return len(degrees) <= 1
    except Exception:
        return False


def get_polynomial_degree(poly_str: str) -> Optional[int]:
    """Get the total degree of a homogeneous polynomial."""
    try:
        x, y, z = symbols('x y z')
        poly = sp.sympify(poly_str, locals={'x': x, 'y': y, 'z': z})
        poly_obj = Poly(poly, x, y, z)

        degrees = set()
        for monom, _ in poly_obj.terms():
            degrees.add(sum(monom))

        if len(degrees) == 1:
            return list(degrees)[0]
        return None
    except Exception:
        return None


# Example polynomials for testing
EXAMPLE_POLYNOMIALS = {
    "Fermat Cubic": "x**3 + y**3 + z**3",
    "Clebsch Cubic": "x**3 + y**3 + z**3 - (x + y + z)**3",
    "Klein Quartic": "x**3*y + y**3*z + z**3*x",
    "Quadric": "x**2 + y**2 - z**2",
    "Twisted Cubic": "x**3 + y**2*z + z**3",
    "Simple Cubic": "x**3 + 2*x**2*y + 3*x*y**2 + y**3 + x**2*z + x*y*z + y**2*z + x*z**2 + y*z**2 + z**3",
}


def get_example_polynomial(name: str) -> Optional[str]:
    """Get an example polynomial by name."""
    return EXAMPLE_POLYNOMIALS.get(name)


def format_polynomial(poly_expr) -> str:
    """Format a SymPy polynomial expression for display."""
    return str(poly_expr)
