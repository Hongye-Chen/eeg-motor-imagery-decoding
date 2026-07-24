"""Model builders for BNCI2014_001 motor-imagery decoding.

CSP and LDA share a pipeline so fitted transforms remain inside training folds.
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
        Number of CSP spatial filters and log-variance features.
    reg : float | str | None
        Covariance regularisation forwarded to :class:`mne.decoding.CSP`
        (e.g. ``"ledoit_wolf"`` or ``"oas"``, or a float shrinkage). ``None``
        uses the empirical covariance.
    random_state : int
        Ignored; CSP and LDA are deterministic with these settings.

    Returns
    -------
    sklearn.pipeline.Pipeline
        ``csp -> lda``. Fit on training data only; ``predict`` on the test set.
    """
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
    """Build braindecode's EEGNet model.

    The returned module emits logits for use with cross-entropy loss.

    Parameters
    ----------
    n_chans, n_times : int
        Input shape per trial: EEG channels and time samples (e.g. 22 and 1001).
    n_classes : int
        Number of motor-imagery classes (4 here).
    F1, D, F2, kernel_length, drop_prob :
        EEGNet hyperparameters. With the defaults, ``F2`` resolves to 16.

    Returns
    -------
    torch.nn.Module
        A braindecode EEGNet module expecting input ``(batch, n_chans, n_times)``.
    """
    # EEGNet was named EEGNetv4 in older braindecode releases.
    try:
        from braindecode.models import EEGNet as _EEGNet
    except ImportError:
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
