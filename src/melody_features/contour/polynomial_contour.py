import numpy as np

__author__ = "David Whyatt"

# I originally wrote this for AMADS, see https://github.com/music-computing/amads
# and this version has been adapted for my melody-features package

from melody_features.core.representations import Melody


class PolynomialContour:
    """A class for computing polynomial contour, as described in the FANTASTIC toolbox [1].
    This approach is discussed in detail in Müllensiefen and Wiggins (2011) [2].

    Polynomial Contour is constructed in 3 simple steps:
    First, the onsets are first centred around the origin of the time axis,
    making a symmetry between the first onset and the last.
    Then, a polynomial model is fit, seeking to predict the pitch values from
    a least squares regression of the centred onset times.
    Finally, the best model is selected using Bayes' Information Criterion,
    stepwise in both directions (as `stepAIC` does in FANTASTIC).

    The final output is the coefficients of the first three non-constant terms,
    i.e. [c1, c2, c3] from p = c0 + c1t + c2t^2 + c3t^3.

    Attributes
    ----------
    melody : Melody
        The melody object containing the melody to analyze.
    coefficients : list[float]
        The polynomial contour coefficients. Returns the first 3 non-constant coefficients
        [c1, c2, c3] of the final selected polynomial contour model.
        The constant term is not included as per the FANTASTIC toolbox specification.

    References
    ----------
    [1] Müllensiefen, D. (2009). Fantastic: Feature ANalysis Technology Accessing
    STatistics (In a Corpus): Technical Report v1.5
    [2] Müllensiefen, D., & Wiggins, G.A. (2011). Polynomial functions as a
    representation of melodic phrase contour.

    Examples
    --------
    Single note melodies return [0.0, 0.0, 0.0] since there is no contour:
    >>> single_note_data = {"MIDI Sequence": "Note(start=0.0, end=1.0, pitch=60, velocity=100)"}
    >>> single_note = Melody(single_note_data)
    >>> pc = PolynomialContour(single_note)
    >>> pc.coefficients
    [0.0, 0.0, 0.0]

    Real melody examples (coefficients verified against FANTASTIC toolbox):
    >>> lick_data = {"MIDI Sequence": "Note(start=0.0, end=1.0, pitch=62, velocity=100)Note(start=1.0, end=2.0, pitch=64, velocity=100)Note(start=2.0, end=3.0, pitch=65, velocity=100)Note(start=3.0, end=4.0, pitch=67, velocity=100)Note(start=4.0, end=6.0, pitch=64, velocity=100)Note(start=6.0, end=7.0, pitch=60, velocity=100)Note(start=7.0, end=8.0, pitch=62, velocity=100)"}
    >>> the_lick = Melody(lick_data)
    >>> pc2 = PolynomialContour(the_lick)
    >>> pc2.coefficients  # Verified against FANTASTIC toolbox
    [-1.501482..., -0.266153..., 0.122057...]
    """

    MAX_DEGREE = 11

    def __init__(self, melody: Melody, parity: bool = False):
        """Initialize the polynomial contour using a Melody object and calculate
        the Polynomial Contour coefficients. Only the first three non-constant coefficients
        are returned, as the constant term is not used in the FANTASTIC toolbox. It is
        believed that the first three polynomial coefficients capture enough variation in
        the contour to be useful.

        Parameters
        ----------
        melody : Melody
            The melody object containing the melody to analyze.
        """
        self.melody = melody
        self.parity = parity
        onsets, pitches = self.get_onsets_and_pitches(melody)
        self._coefficients = self.calculate_coefficients(onsets, pitches)

    @property
    def coefficients(self) -> list[float]:
        """The first three non-constant polynomial-contour coefficients.

        Polynomial contour fits pitch as a polynomial function of centered onset
        time, then selects a model by Bayesian information criterion. This feature
        returns the linear, quadratic, and cubic terms `[c1, c2, c3]` from
        `p = c0 + c1*t + c2*t**2 + c3*t**3`. The intercept `c0` is omitted
        because it represents absolute pitch height rather than contour shape.

        Returns
        -------
        list[float]
            First three non-constant coefficients `[c1, c2, c3]` of the selected
            polynomial model, padded with zeros if needed. Melodies with fewer than
            two notes return `[0.0, 0.0, 0.0]`.
        """
        return self._coefficients

    def calculate_coefficients(
        self, onsets: list[float], pitches: list[int]
    ) -> list[float]:
        """The first 3 non-constant coefficients of the polynomial contour.

        Parameters
        ----------
        onsets : list[float]
            List of onset times from the score
        pitches : list[int]
            List of pitch values from the score

        Returns
        -------
        list[float]
            First 3 coefficients [c1, c2, c3] of the polynomial contour, with zeros
            padded if needed. For melodies with fewer than 2 notes, returns [0.0, 0.0, 0.0]
            since there is no meaningful contour to analyze.
        """
        if len(onsets) <= 1:
            return [0.0, 0.0, 0.0]
        # A melody on one pitch has no contour: FANTASTIC returns zeros, and a
        # fit would only return rounding noise (#44).
        if len(set(pitches)) == 1:
            return [0.0, 0.0, 0.0]
        # FANTASTIC: no polynomial for phrases longer than 30 seconds.
        if self.parity and onsets[-1] - onsets[0] > 30:
            return [float("nan")] * 3

        centered_onsets = self.center_onset_times(onsets)
        # FANTASTIC fits powers 1 to n/2 (at least 2) and reads coefficients
        # up to power 11, the most a 23-note phrase allows.
        m = min(max(2, len(onsets) // 2), self.MAX_DEGREE)
        coefficients = self.select_model(centered_onsets, pitches, m)
        return [float(c) for c in coefficients]

    def get_onsets_and_pitches(self, melody: Melody) -> tuple[list[float], list[int]]:
        """Extract onset times and pitches from a Melody object.

        Parameters
        ----------
        melody : Melody
            The Melody object to extract data from

        Returns
        -------
        tuple[list[float], list[int]]
            A tuple containing (onset_times, pitch_values)
        """
        return melody.starts, melody.pitches

    def center_onset_times(self, onsets: list[float]) -> list[float]:
        """Center onset times around their midpoint. This produces a symmetric axis
        of onset times, which is used later to fit the polynomial.

        For single-note melodies, returns [0.0] since there is no meaningful contour
        to analyze.

        Parameters
        ----------
        onsets : list[float]
            List of onset times to center

        Returns
        -------
        list[float]
            List of centered onset times. Returns [0.0] for single-note melodies.
        """
        if len(onsets) <= 1:
            return [0.0] * len(onsets)

        # Calculate midpoint using first and last onset times
        midpoint = (onsets[0] + onsets[-1]) / 2
        # Subtract midpoint from each onset time
        centered_onsets = [time - midpoint for time in onsets]
        return centered_onsets

    def fit_polynomial(
        self, centered_onsets: list[float], pitches: list[int], m: int
    ) -> list[float]:
        """Fit a polynomial model to the melody contour using least squares regression.

        The polynomial has the form:
        p = c0 + c1*t + c2*t^2 + ... + cm*t^m

        where m = n // 2 (n = number of notes) and t are centered onset times.

        Parameters
        ----------
        centered_onsets : list[float]
            List of centered onset times
        pitches : list[int]
            List of pitch values
        m : int
            Maximum polynomial degree to use

        Returns
        -------
        list[float]
            The coefficients [c0, c1, ..., cm] of the fitted polynomial
        """

        n = len(pitches)
        if n <= 1:
            return [float(pitches[0]) if n == 1 else 0.0]

        # Create predictor matrix X where each column is t^i
        x = np.array(
            [[t**i for i in range(m + 1)] for t in centered_onsets], dtype=float
        )
        y = np.array(pitches, dtype=float)

        # Use numpy's least squares solver
        coeffs = np.linalg.lstsq(x, y, rcond=None)[0]

        return coeffs.tolist()

    def select_model(
        self, centered_onsets: list[float], pitches: list[int], m: int
    ) -> list[float]:
        """Select powers of onset time by stepwise BIC, in both directions.

        Starts from the model with powers 1 to `m` and, like R's
        `MASS::stepAIC(direction = "both", k = log(n))` used by FANTASTIC,
        repeatedly removes or adds the one power that lowers the BIC most,
        stopping when no change lowers it. The intercept is always kept.

        Parameters
        ----------
        centered_onsets : list[float]
            List of centered onset times
        pitches : list[int]
            List of pitch values
        m : int
            Maximum polynomial degree to consider

        Returns
        -------
        list[float]
            The coefficients [c1, c2, c3] of the selected polynomial model
        """
        t = np.asarray(centered_onsets, dtype=float)
        y = np.asarray(pitches, dtype=float)
        n = len(y)
        # Fit on onsets scaled to [-1, 1] for numerical stability; the
        # coefficient of t**k is then b_k / scale**k. Scaling does not change
        # any model's residuals, so it does not change the selection.
        scale = float(np.max(np.abs(t))) or 1.0
        u = t / scale
        powers = {k: u**k for k in range(1, m + 1)}

        cache: dict = {}

        def fit(terms: frozenset):
            if terms not in cache:
                ordered = sorted(terms)
                x = np.column_stack([np.ones(n)] + [powers[k] for k in ordered])
                coeffs, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
                rss = float(np.sum((y - x @ coeffs) ** 2))
                cache[terms] = (self._calculate_bic(rss, n, rank), ordered, coeffs)
            return cache[terms]

        current = frozenset(range(1, m + 1))
        current_bic = fit(current)[0]
        while True:
            candidates = [current - {k} for k in current]
            candidates += [current | {k} for k in range(1, m + 1) if k not in current]
            if not candidates:
                break
            best = min(candidates, key=lambda terms: (fit(terms)[0], sorted(terms)))
            if fit(best)[0] < current_bic:
                current, current_bic = best, fit(best)[0]
            else:
                break

        _, ordered, coeffs = fit(current)
        result = [0.0, 0.0, 0.0]
        for k, b in zip(ordered, coeffs[1:]):
            if k <= 3:
                result[k - 1] = float(b / scale**k)
        return result

    @staticmethod
    def _calculate_bic(rss: float, n: int, n_params: int) -> float:
        """BIC as computed by R's `extractAIC` for a linear model with `k = log(n)`.

        `n * log(RSS / n) + log(n) * p`, where `p` counts the fitted
        coefficients, intercept included. The residual sum of squares is
        floored at `n * 1e-12`, so that a model that fits exactly does not
        score minus infinity and a simpler exact model can still be preferred.
        """
        rss = max(rss, n * 1e-12)
        return n * np.log(rss / n) + n_params * np.log(n)


def polynomial_contour_coefficients(melody: Melody) -> list[float]:
    """Calculate polynomial contour coefficients for a melody.
    
    This is a convenience function that creates a PolynomialContour object
    and returns its coefficients. Useful for integration with the features module.
    
    Parameters
    ----------
    melody : Melody
        The melody object to analyze
        
    Returns
    -------
    list[float]
        The first 3 polynomial contour coefficients [c1, c2, c3]
    """
    pc = PolynomialContour(melody)
    return pc.coefficients
