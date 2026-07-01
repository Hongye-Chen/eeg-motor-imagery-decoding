"""Model builders for BNCI2014_001 motor-imagery decoding.

The first traditional baseline is CSP + LDA: Common Spatial Patterns spatially
filter the band-passed EEG into log-variance features, then Linear Discriminant
Analysis classifies them. CSP is *fitted* (it uses the training labels), so it
lives in the model step and must be fit on the training session only - never on
the held-out test session. Wrapping CSP and LDA in one scikit-learn ``Pipeline``
makes that guarantee structural: ``fit`` only ever sees training data.
"""

from __future__ import annotations

from typing import Optional, Union

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


def build_csp_lda(
    n_components: int = 8,
    reg: Optional[Union[float, str]] = None,
    random_state: int = 42,
) -> Pipeline:
    """Build the CSP + LDA pipeline.

    Parameters
    ----------
    n_components : int
        Number of CSP spatial filters / log-variance features. Fixed default of
        8 for the first 4-class baseline; deliberately not tuned.
    reg : float | str | None
        Covariance regularisation forwarded to :class:`mne.decoding.CSP`
        (e.g. ``"ledoit_wolf"`` or ``"oas"``, or a float shrinkage). ``None``
        uses the empirical covariance.
    random_state : int
        Recorded for reproducibility. CSP (eigendecomposition) and LDA (svd)
        are deterministic, so this mainly documents the run.

    Returns
    -------
    sklearn.pipeline.Pipeline
        ``csp -> lda``. Fit on training data only; ``predict`` on the test set.
    """
    # Imported lazily so that `import eeg_bci` does not pull in MNE.
    from mne.decoding import CSP

    csp = CSP(
        n_components=n_components,
        reg=reg,
        log=True,
        norm_trace=False,
    )
    lda = LinearDiscriminantAnalysis(solver="svd")
    return Pipeline([("csp", csp), ("lda", lda)])
