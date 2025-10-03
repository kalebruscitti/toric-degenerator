"""
Core module for computing toric degenerations of homogeneous polynomials.
"""

import sympy as sp
from sympy import symbols, degree, LC, LM, expand, Poly
from typing import List, Tuple, Dict, Union, Callable
import numpy as np


class ToricDegenerator:
    """
    Computes toric degenerations of homogeneous polynomials in three variables.
    """

    def __init__(self, polynomial_str: str, matching_field: Union[str, Dict[Tuple, float]] = "tropical",
                 custom_weight_function: Callable = None):
        """
        Initialize the toric degenerator.

        Args:
            polynomial_str: String representation of homogeneous polynomial in x, y, z
            matching_field: Type of matching field ("tropical", "lex", "graded_lex", "custom")
                           OR a dictionary mapping exponent tuples to weights
            custom_weight_function: Optional function that takes a monomial dict and returns a weight
        """
        self.x, self.y, self.z, self.t = symbols('x y z t')
        self.polynomial_str = polynomial_str
        self.matching_field = matching_field
        self.custom_weight_function = custom_weight_function
        self.original_poly = self._parse_polynomial(polynomial_str)

    def _parse_polynomial(self, poly_str: str):
        """Parse string into SymPy polynomial."""
        try:
            poly = sp.sympify(poly_str, locals={'x': self.x, 'y': self.y, 'z': self.z})
            return poly
        except Exception as e:
            raise ValueError(f"Invalid polynomial: {e}")

    def is_homogeneous(self) -> bool:
        """Check if the polynomial is homogeneous."""
        poly = Poly(self.original_poly, self.x, self.y, self.z)
        degrees = set()
        for monom, coeff in poly.terms():
            degrees.add(sum(monom))
        return len(degrees) <= 1

    def get_monomials(self) -> List[Tuple]:
        """Extract all monomials with their coefficients and exponents."""
        poly = Poly(self.original_poly, self.x, self.y, self.z)
        monomials = []
        for monom, coeff in poly.terms():
            monomials.append({
                'coefficient': float(coeff),
                'exponents': monom,  # (i, j, k) for x^i * y^j * z^k
                'term': coeff * self.x**monom[0] * self.y**monom[1] * self.z**monom[2]
            })
        return monomials

    def compute_newton_polytope(self) -> np.ndarray:
        """
        Compute the Newton polytope (convex hull of exponent vectors).
        Returns array of exponent vectors.
        """
        monomials = self.get_monomials()
        exponents = np.array([m['exponents'] for m in monomials])
        return exponents

    def _compute_weights(self) -> Dict[Tuple, float]:
        """
        Compute weights for each monomial based on the matching field.
        This determines the tropical/toric structure.
        """
        monomials = self.get_monomials()
        weights = {}

        # If matching_field is a dictionary, use it directly
        if isinstance(self.matching_field, dict):
            return self.matching_field

        # If custom weight function is provided
        if self.matching_field == "custom" and self.custom_weight_function is not None:
            for m in monomials:
                weights[m['exponents']] = self.custom_weight_function(m)
            return weights

        if self.matching_field == "tropical":
            # Tropical weights: use log of absolute values of coefficients
            for m in monomials:
                coeff = abs(m['coefficient'])
                if coeff > 0:
                    weights[m['exponents']] = -np.log(coeff)
                else:
                    weights[m['exponents']] = 0

        elif self.matching_field == "lex":
            # Lexicographic ordering
            for i, m in enumerate(monomials):
                weights[m['exponents']] = float(i)

        elif self.matching_field == "graded_lex":
            # Graded lexicographic ordering
            for m in monomials:
                exp = m['exponents']
                weights[exp] = sum(exp) * 1000 + exp[0] * 100 + exp[1] * 10 + exp[2]

        else:
            # Default: uniform weights
            for m in monomials:
                weights[m['exponents']] = 1.0

        return weights

    def compute_toric_degeneration(self) -> sp.Expr:
        """
        Compute the toric degeneration F(x, y, z, t).

        The toric degeneration is constructed by introducing a parameter t and
        weighting each monomial according to the matching field.
        """
        weights = self._compute_weights()
        monomials = self.get_monomials()

        if not weights:
            return self.original_poly

        # Normalize weights so minimum is 0
        min_weight = min(weights.values())
        normalized_weights = {k: v - min_weight for k, v in weights.items()}

        # Construct F(x, y, z, t) = sum of c_i * t^w_i * x^a_i * y^b_i * z^c_i
        degeneration = 0
        for m in monomials:
            exp = m['exponents']
            weight = normalized_weights[exp]
            term = m['coefficient'] * (self.t ** weight) * \
                   (self.x ** exp[0]) * (self.y ** exp[1]) * (self.z ** exp[2])
            degeneration += term

        return expand(degeneration)

    def evaluate_at_t(self, degeneration, t_value: float) -> sp.Expr:
        """Evaluate the toric degeneration at a specific t value."""
        return degeneration.subs(self.t, t_value)

    def get_initial_form(self) -> sp.Expr:
        """
        Get the initial form (limit as t -> 0).
        This is the 'degenerate' polynomial.
        """
        degeneration = self.compute_toric_degeneration()
        return self.evaluate_at_t(degeneration, 0)

    def get_info(self) -> Dict:
        """Get comprehensive information about the polynomial and its degeneration."""
        monomials = self.get_monomials()
        degeneration = self.compute_toric_degeneration()
        initial_form = self.get_initial_form()

        return {
            'original': self.original_poly,
            'original_str': str(self.original_poly),
            'is_homogeneous': self.is_homogeneous(),
            'num_monomials': len(monomials),
            'monomials': monomials,
            'degeneration': degeneration,
            'degeneration_str': str(degeneration),
            'initial_form': initial_form,
            'initial_form_str': str(initial_form),
            'matching_field': self.matching_field,
            'weights': self._compute_weights(),
            'newton_polytope': self.compute_newton_polytope().tolist()
        }
