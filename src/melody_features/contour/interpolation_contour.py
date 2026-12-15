"""Calculates the Interpolation Contour of a melody, along with related features, as
implemented in the FANTASTIC toolbox of Müllensiefen (2009) [1].
Includes a modified version of the FANTASTIC method that is better suited to short melodies
than the original implementation. This 'AMADS' method defines turning points using reversals.
All features are returned for either method.
"""

__author__ = "David Whyatt"

import numpy as np


class InterpolationContour:
    """Class for calculating and analyzing the interpolation contours of melodies, according to
    Müllensiefen (2009) [1]. This representation was first formalised by Steinbeck (1982)
    [2], and informed a variant of the present implementation in Müllensiefen & Frieler
    (2006) [3].
    An interpolation contour is produced by first identifying turning points in the melody,
    and then interpolating a linear gradient between each turning point. The resulting list
    of values represents the gradient of the melody at evenly spaced points in time.
    """

    def __init__(
        self,
        pitches: list[int],
        times: list[float],
        method: str = "amads",
        parity: bool = False,
    ):
        """Initialize with pitch and time values.

        Parameters
        ----------
        pitches : list[int]
            Array of pitch values
        times : list[float]
            Array of onset times in seconds
        method : str, optional
            Method to use for contour calculation, either `"fantastic"` or `"amads"`.
            Defaults to `"amads"`.
        parity : bool, optional
            Reproduce the FANTASTIC R code: a lone turning point, or one whose
            neighbours share a pitch, is ignored, and the features are read
            from gradients sampled 10 times a second (rounded). By default
            every turning point counts and each gradient is weighted by the
            exact duration of its segment.

        Raises
        ------
        ValueError
            If times and pitches are not the same length
            If method is not "fantastic" or "amads"

        Examples
        --------
        >>> happy_birthday_pitches = [
        ...     60, 60, 62, 60, 65, 64, 60, 60, 62, 60, 67, 65,
        ...     60, 60, 72, 69, 67, 65, 64, 70, 69, 65, 67, 65
        ... ]
        >>> happy_birthday_times = [
        ...     0, 0.75, 1, 2, 3, 4, 6, 6.75, 7, 8, 9, 10,
        ...     12, 12.75, 13, 14, 15, 16, 17, 18, 18.75, 19, 20, 21
        ... ]
        >>> ic = InterpolationContour(
        ...     happy_birthday_pitches,
        ...     happy_birthday_times,
        ...     method="fantastic",
        ... )
        >>> ic.direction_changes
        1.0
        >>> ic.class_label
        'dbbb'
        >>> ic.mean_gradient
        3.19...
        >>> ic.gradient_std
        6.100...
        >>> ic.global_direction
        1

        References
        ----------
        [1] Müllensiefen, D. (2009). Fantastic: Feature ANalysis Technology Accessing
        STatistics (In a Corpus): Technical Report v1.5
        [2] W. Steinbeck, Struktur und Ähnlichkeit: Methoden automatisierter Melodieanalyse. Bärenreiter, 1982.
        [3] Müllensiefen, D. & Frieler, K. (2006). Cognitive Adequacy in the Measurement
        of Melodic Similarity: Algorithmic vs. Human Judgments
        """
        if len(times) != len(pitches):
            raise ValueError(
                f"Times and pitches must have the same length, got {len(times)} and {len(pitches)}"
            )
        if method not in ["fantastic", "amads"]:
            raise ValueError(
                f"Method must be either 'fantastic' or 'amads', got {method}"
            )

        self.times = times
        self.pitches = pitches
        self.method = method
        self.parity = parity
        self._degenerate = len(pitches) < 2
        if self._degenerate:
            # No gradient without two notes (#21, #39): the numeric features
            # are NaN, and global_direction and class_label are None.
            self.contour = [float("nan")]
            return
        points = self._turning_points(pitches, times, method, parity)
        tp_pitch = np.asarray(points[0], dtype=float)
        tp_time = np.asarray(points[1], dtype=float)
        durations = np.abs(np.diff(tp_time))
        with np.errstate(divide="ignore", invalid="ignore"):
            gradients = np.diff(tp_pitch) / np.diff(tp_time)
        keep = durations > 0
        # Each gradient with the exact length of its segment, in seconds.
        self._gradients = gradients[keep]
        self._durations = durations[keep]
        # FANTASTIC's representation: each gradient repeated 10 times a
        # second, rounded. Used by the features only with parity=True.
        self.contour = self._sample(gradients, durations, method)

    @staticmethod
    def _is_strict_extremum(pitches: list[int], i: int) -> bool:
        """A note higher or lower than both neighbours."""
        return (pitches[i] > pitches[i - 1] and pitches[i] > pitches[i + 1]) or (
            pitches[i] < pitches[i - 1] and pitches[i] < pitches[i + 1]
        )

    @staticmethod
    def _is_turning_point_fantastic(pitches: list[int], i: int) -> bool:
        """Helper method to determine if a point is a turning point in FANTASTIC method."""
        return any(
            [
                (pitches[i - 1] < pitches[i] and pitches[i] > pitches[i + 1]),
                (pitches[i - 1] > pitches[i] and pitches[i] < pitches[i + 1]),
                (
                    pitches[i - 1] == pitches[i]
                    and pitches[i - 2] < pitches[i]
                    and pitches[i] > pitches[i + 1]
                ),
                (
                    pitches[i - 1] < pitches[i]
                    and pitches[i] == pitches[i + 1]
                    and pitches[i + 2] > pitches[i]
                ),
                (
                    pitches[i - 1] == pitches[i]
                    and pitches[i - 2] > pitches[i]
                    and pitches[i] < pitches[i + 1]
                ),
                (
                    pitches[i - 1] > pitches[i]
                    and pitches[i] == pitches[i + 1]
                    and pitches[i + 2] < pitches[i]
                ),
            ]
        )

    @staticmethod
    def calculate_interpolation_contour(
        pitches: list[int], times: list[float], method: str = "amads", parity: bool = False
    ) -> list[float]:
        """Calculate the interpolation contour representation of a melody [1].

        Returns
        -------
        list[float]
            The gradient between successive turning points, repeated 10 times
            per second of its segment (rounded), as FANTASTIC samples it
        """
        tp_pitch, tp_time = InterpolationContour._turning_points(pitches, times, method, parity)
        with np.errstate(divide="ignore", invalid="ignore"):
            gradients = np.diff(tp_pitch) / np.diff(tp_time)
        durations = np.abs(np.diff(tp_time))
        return InterpolationContour._sample(gradients, durations, method)

    @staticmethod
    def _sample(gradients: np.ndarray, durations: np.ndarray, method: str) -> list[float]:
        if method == "amads" and len(gradients) == 0:
            return [0.0]
        if method == "amads" and len(gradients) == 1:
            return [float(gradients[0])]
        samples_per_duration = np.round(np.asarray(durations) * 10).astype(int)
        return [float(x) for x in np.repeat(gradients, samples_per_duration)]

    @staticmethod
    def _turning_points(
        pitches: list[int], times: list[float], method: str, parity: bool = False
    ) -> tuple[list[float], list[float]]:
        if method == "fantastic":
            return InterpolationContour._fantastic_turning_points(pitches, times, parity)
        return InterpolationContour._amads_turning_points(pitches, times)

    @staticmethod
    def _fantastic_turning_points(
        pitches: list[int], times: list[float], parity: bool = False
    ) -> tuple[list[float], list[float]]:
        # Candidate turning points: the interior notes that are local extrema.
        candidate_times = []
        # Melodies of 3 or 4 notes: FANTASTIC tests strict local extrema only,
        # since the six-condition test reads two notes either side (#44).
        if len(pitches) in [3, 4]:
            for i in range(1, len(pitches) - 1):
                if InterpolationContour._is_strict_extremum(pitches, i):
                    candidate_times.append(times[i])
        else:
            for i in range(1, len(pitches) - 1):
                if i in (1, len(pitches) - 2):
                    # The six-condition test needs two notes either side, so
                    # FANTASTIC never tests the second or second-to-last
                    # note. By default they count when they are strict local
                    # extrema; parity keeps R's behaviour.
                    if not parity and InterpolationContour._is_strict_extremum(pitches, i):
                        candidate_times.append(times[i])
                elif InterpolationContour._is_turning_point_fantastic(pitches, i):
                    candidate_times.append(times[i])

        turning_points_pitch = [pitches[0]]
        turning_points_time = [times[0]]
        if parity:
            # FANTASTIC's R code counts the first note among the candidates
            # and needs more than 2, so a single interior candidate is
            # ignored; it also drops an extremum whose two neighbours are at
            # the same pitch. Either way an arch such as 60 62 64 62 60
            # becomes a flat line. Reproduced only with parity=True.
            if len(candidate_times) >= 2:
                for i in range(1, len(pitches) - 1):
                    if times[i] in candidate_times and pitches[i - 1] != pitches[i + 1]:
                        turning_points_pitch.append(pitches[i])
                        turning_points_time.append(times[i])
        else:
            for i in range(1, len(pitches) - 1):
                if times[i] in candidate_times:
                    turning_points_pitch.append(pitches[i])
                    turning_points_time.append(times[i])
        turning_points_pitch.append(pitches[-1])
        turning_points_time.append(times[-1])
        return turning_points_pitch, turning_points_time

    @staticmethod
    def _remove_repeated_notes(
        pitches: list[int], times: list[float]
    ) -> tuple[list[int], list[float]]:
        """Remove repeated notes, keeping only the middle occurrence."""
        unique_pitches, unique_times = [], []
        i = 0
        while i < len(pitches):
            start_idx = i
            while i < len(pitches) - 1 and pitches[i + 1] == pitches[i]:
                i += 1
            mid_idx = start_idx + (i - start_idx) // 2
            unique_pitches.append(pitches[mid_idx])
            unique_times.append(times[mid_idx])
            i += 1
        return unique_pitches, unique_times

    @staticmethod
    def _amads_turning_points(
        pitches: list[int], times: list[float]
    ) -> tuple[list[float], list[float]]:
        reversals_pitches = [pitches[0]]
        reversals_time = [times[0]]

        # Remove repeated notes
        pitches, times = InterpolationContour._remove_repeated_notes(pitches, times)

        # Find reversals
        for i in range(2, len(pitches)):
            if (
                pitches[i] < pitches[i - 1] > pitches[i - 2]
                or pitches[i] > pitches[i - 1] < pitches[i - 2]
            ):
                reversals_pitches.append(pitches[i - 1])
                reversals_time.append(times[i - 1])

        # Add last note
        reversals_pitches.append(pitches[-1])
        reversals_time.append(times[-1])
        return reversals_pitches, reversals_time

    def _weights(self) -> np.ndarray:
        return self._durations / self._durations.sum()

    @property
    def global_direction(self) -> int:
        """The overall direction of the interpolation-contour gradients.

        This feature sums the interpolation-contour gradient samples and returns
        the sign of that sum. A positive value indicates that upward gradients
        dominate overall, a negative value indicates that downward gradients
        dominate overall, and zero indicates that the sampled upward and downward
        gradients balance out.

        Returns
        -------
        int
            `1` if the summed gradients are positive, `0` if the sum is zero,
            and `-1` if the summed gradients are negative.

        Note
        ----
        This is a net direction metric. Opposing upward and downward sections can
        cancel, resulting in `0` even when the contour is not flat. Gradients are
        weighted by the exact duration of their segment, so the result is the
        sign of the pitch change from the first note to the last; with
        `parity=True` the rounded samples are summed, as in FANTASTIC. Defaults to the
        `"amads"` turning-point method (reversals), which is more robust for short
        melodies than the original FANTASTIC contour-extrema rules. Pass
        `method="fantastic"` for the original behaviour.

        Examples
        --------
        Flat overall contour direction (returns the same using FANTASTIC method)
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.global_direction
        0

        Upwards contour direction (returns the same using FANTASTIC method)
        >>> ic = InterpolationContour([60, 62, 64, 65, 67], [0, 1, 2, 3, 4])
        >>> ic.global_direction
        1

        Downwards contour direction (returns the same using FANTASTIC method)
        >>> ic = InterpolationContour([67, 65, 67, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.global_direction
        -1
        """
        if self._degenerate:
            return None
        if self.parity:
            total = sum(self.contour)
            return int(np.sign(total)) if np.isfinite(total) else float("nan")
        # Each gradient times its segment's duration is that segment's pitch
        # change, so the exactly weighted sum is the change from the first
        # note to the last (both methods interpolate between them). The sampled contour rounds each duration to
        # 0.1 s, which can flip the sign of a sum that is zero in exact
        # arithmetic (e.g. an arch-shaped melody) (#44).
        return int(np.sign(self.pitches[-1] - self.pitches[0]))

    @property
    def mean_gradient(self) -> float:
        """The mean absolute gradient of the interpolation contour.

        The interpolation contour is represented as a sequence of local gradients
        between contour turning points. This feature takes the absolute value of
        each gradient and averages them, weighted by the duration of their
        segments, so upward and downward slopes contribute equally. With
        `parity=True` the mean is over FANTASTIC's samples (10 per second,
        rounded), so a segment shorter than 0.05 s is dropped. Larger values indicate steeper pitch movement
        between turning points.

        Returns
        -------
        float
            Mean absolute interpolation-contour gradient.

        Note
        ----
        Defaults to the `"amads"` turning-point method (reversals), which is more
        robust for short melodies than the original FANTASTIC contour-extrema rules.
        Pass `method="fantastic"` for the original behaviour.

        Examples
        --------
        Steps of 2 semitones per second
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.mean_gradient
        2.0

        FANTASTIC's R code ignores this lone peak and returns 0.0; that is
        reproduced only with `parity=True`
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic")
        >>> ic.mean_gradient
        2.0
        >>> InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic", parity=True).mean_gradient
        0.0
        """
        if self._degenerate:
            return float("nan")
        if self.parity:
            return float(np.mean(np.abs(self.contour)))
        if self._gradients.size == 0:
            return float("nan")
        return float(np.sum(self._weights() * np.abs(self._gradients)))

    @property
    def gradient_std(self) -> float:
        """The standard deviation of interpolation-contour gradients.

        This feature measures how much the gradients vary around their mean,
        each weighted by the duration of its segment. With `parity=True` it is
        the sample standard deviation (`ddof=1`) of FANTASTIC's rounded
        10-per-second samples. A contour with one gradient returns `0.0`.

        Returns
        -------
        float
            Duration-weighted standard deviation of the gradients.

        Note
        ----
        Defaults to the `"amads"` turning-point method (reversals), which is more
        robust for short melodies than the original FANTASTIC contour-extrema rules.
        Pass `method="fantastic"` for the original behaviour.

        Examples
        --------
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.gradient_std
        2.0

        With `parity=True`, FANTASTIC's R code ignores this lone peak
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic", parity=True)
        >>> ic.gradient_std
        0.0
        
        Single gradient value returns 0.0 (no variation)
        >>> ic = InterpolationContour([60, 67], [0, 1])
        >>> ic.gradient_std
        0.0
        """
        # Handle edge case where there's only one gradient value
        if self._degenerate:
            return float("nan")
        if self.parity:
            if len(self.contour) < 2:
                return 0.0
            return float(np.std(self.contour, ddof=1))
        if self._gradients.size == 0:
            return float("nan")
        weights = self._weights()
        mean = np.sum(weights * self._gradients)
        return float(np.sqrt(np.sum(weights * (self._gradients - mean) ** 2)))

    @property
    def direction_changes(self) -> float:
        """The proportion of interpolation-contour transitions that reverse direction.

        The interpolation contour is a sequence of gradient samples. Consecutive
        samples with the same gradient belong to the same interpolation-gradient
        run, so they do not increase the denominator. The denominator is the number
        of transitions between distinct gradient runs; the numerator is the number
        of those transitions where the gradient changes sign.

        For example, the sampled contour `[2, 2, 1, 1, -1, -1]` has three
        gradient runs, `[2, 1, -1]`. It has two transitions between runs, but
        only `1 -> -1` reverses direction, so the feature value is
        `1 / 2 = 0.5`.

        Returns
        -------
        float
            The number of sign-reversing transitions divided by the number of
            transitions between distinct interpolation-gradient runs. Returns
            `0.0` when there are no transitions between distinct gradient runs.

        Note
        ----
        Defaults to the `"amads"` turning-point method (reversals), which is more
        robust for short melodies than the original FANTASTIC contour-extrema rules.
        Pass `method="fantastic"` for the original behaviour.

        Examples
        --------
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.direction_changes
        1.0

        With `parity=True`, FANTASTIC's R code ignores this lone peak
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic", parity=True)
        >>> ic.direction_changes
        0.0
        """
        if self._degenerate:
            return float("nan")
        # By default one value per segment; with parity the 10-per-second
        # samples, whose rounding can drop a short segment.
        contour_array = np.array(self.contour if self.parity else self._gradients)
        if contour_array.size < 2:
            return 0.0
        # Calculate products of consecutive gradients
        consecutive_products = contour_array[:-1] * contour_array[1:]

        # Get signs of products and count negative ones (direction changes)
        product_signs = np.sign(consecutive_products)
        direction_changes = np.sum(np.abs(product_signs[product_signs == -1]))

        # Count total gradient changes (where consecutive values are different)
        total_changes = np.sum(contour_array[:-1] != contour_array[1:])

        # Avoid division by zero
        if total_changes == 0:
            return 0.0

        return float(direction_changes / total_changes)

    @property
    def class_label(self) -> str:
        """A four-symbol categorical summary of interpolation-contour gradients.

        The interpolation contour is read at four equally spaced times, from
        the first onset to the last (with `parity=True`, at four equally
        spaced positions in FANTASTIC's list of samples).
        Each sampled gradient is measured in semitones per second, rescaled to
        semitones per 0.25 seconds, and assigned to one of five ordered categories
        from strong downward motion to strong upward motion. The returned string
        preserves temporal order, so `"ddbb"` means that the first two sampled
        regions are upward and the last two are downward.

        Categories are defined as follows:

        - `"a"`: strong downward motion; normalized gradient <= -1.45.
        - `"b"`: downward motion; -1.45 < normalized gradient <= -0.45.
        - `"c"`: approximately flat; -0.45 < normalized gradient < 0.45.
        - `"d"`: upward motion; 0.45 <= normalized gradient < 1.45.
        - `"e"`: strong upward motion; normalized gradient >= 1.45.

        Returns
        -------
        str
            A string of length four whose characters are drawn from `"a"` to
            `"e"`. Each character gives the gradient category at one sampled
            position in the interpolation contour.

        Note
        ----
        Returned labels are letters (`"a"`-`"e"`). Numeric codes (`-2` to
        `2`) are threshold descriptions only and are not returned by this property.
        Defaults to the `"amads"` turning-point method (reversals), which is more
        robust for short melodies than the original FANTASTIC contour-extrema rules.
        Pass `method="fantastic"` for the original behaviour.

        Examples
        --------
        Upwards, then downwards contour
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4])
        >>> ic.class_label
        'ddbb'

        With `parity=True`, FANTASTIC's R code ignores this lone peak and
        returns 'cccc', as though the contour were flat
        >>> ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic", parity=True)
        >>> ic.class_label
        'cccc'
        """
        if self._degenerate:
            return None
        if self.parity:
            # 4 equally spaced positions in the list of samples.
            n = len(self.contour)
            indices = np.linspace(0, n - 1, 4, dtype=int)
            sampled_points = [self.contour[i] for i in indices]
        else:
            if self._gradients.size == 0:
                return None
            # The gradient in force at 4 equally spaced times from the first
            # onset to the last.
            ends = np.cumsum(self._durations)
            times = np.linspace(0.0, ends[-1], 4)
            segment = np.minimum(
                np.searchsorted(ends, times, side="right"), len(ends) - 1
            )
            sampled_points = list(self._gradients[segment])

        # Normalize the gradients to a norm where value of 1 corresponds to a semitone
        # change in pitch over 0.25 seconds.
        # Given that base pitch and time units are 1 second and 1 semitone respectively,
        # just divide by 4
        norm_gradients = np.array(sampled_points) * 0.25
        classes = ""
        for grad in norm_gradients:
            if grad <= -1.45:
                classes += "a"  # strong down
            elif -1.45 < grad <= -0.45:
                classes += "b"  # down
            elif -0.45 < grad < 0.45:
                classes += "c"  # flat
            elif 0.45 <= grad < 1.45:
                classes += "d"  # up
            else:
                classes += "e"  # strong up

        return classes
