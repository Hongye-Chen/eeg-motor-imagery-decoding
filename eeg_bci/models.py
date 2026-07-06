"""Model builders for BNCI2014_001 motor-imagery decoding.

The first traditional baseline is CSP + LDA: Common Spatial Patterns spatially
filter the band-passed EEG into log-variance features, then Linear Discriminant
Analysis classifies them. CSP is *fitted* (it uses the training labels), so it
lives in the model step and must be fit on the training session only - never on
the held-out test session. Wrapping CSP and LDA in one scikit-learn ``Pipeline``
makes that guarantee structural: ``fit`` only ever sees training data.
"""

from __future__ import annotations

from typing import Any, Optional, Union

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


def eegnet_effective_f2(f1: int, d: int, f2: Optional[int]) -> int:
    """Resolve EEGNet's F2 the way braindecode does (``F2 = F1 * D`` if unset)."""
    return int(f2) if f2 is not None else int(f1) * int(d)


def build_eegnet(
    n_chans: int,
    n_times: int,
    n_classes: int = 4,
    *,
    F1: int = 8,
    D: int = 2,
    F2: Optional[int] = None,
    kernel_length: int = 64,
    drop_prob: float = 0.25,
) -> Any:
    """Build braindecode's EEGNet / EEGNetv4 (EEGNet-8,2) for 4-class motor imagery.

    Uses the mature braindecode implementation rather than a hand-rolled network.
    braindecode (>= 0.8) models output raw class **logits**, so train the returned
    module with :class:`torch.nn.CrossEntropyLoss` (not NLLLoss / log-softmax).

    Parameters
    ----------
    n_chans, n_times : int
        Input shape per trial: EEG channels and time samples (e.g. 22 and 1001).
    n_classes : int
        Number of motor-imagery classes (4 here).
    F1, D, F2, kernel_length, drop_prob :
        Standard EEGNet hyper-parameters. Defaults reproduce EEGNet-8,2
        (``F2=None`` -> ``F1 * D = 16``); deliberately not tuned for the baseline.

    Returns
    -------
    torch.nn.Module
        A braindecode EEGNet module expecting input ``(batch, n_chans, n_times)``.
    """
    # Imported lazily so that `import eeg_bci` does not pull in torch/braindecode.
    # braindecode renamed ``EEGNetv4`` -> ``EEGNet``; prefer the new name and fall
    # back to the old alias so this works across braindecode versions.
    try:
        from braindecode.models import EEGNet as _EEGNet
    except ImportError:  # older braindecode
        from braindecode.models import EEGNetv4 as _EEGNet

    return _EEGNet(
        n_chans=n_chans,
        n_outputs=n_classes,
        n_times=n_times,
        F1=F1,
        D=D,
        F2=F2,
        kernel_length=kernel_length,
        drop_prob=drop_prob,
    )
