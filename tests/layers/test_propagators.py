from jax import numpy as np, config

config.update("jax_debug_nans", True)
import pytest
from dLux.layers import (
    MFT,
    FFT,
    ShiftedMFT,
    FarFieldFresnel,
    AngularSpectrum,
)
from dLux import Wavefront


wf = Wavefront(16, 1, 1e-6)


@pytest.fixture
def pad():
    return 2


@pytest.fixture
def npixels():
    return 8


@pytest.fixture
def pixel_scale():
    return 1 / 16


@pytest.fixture
def shift():
    return np.ones(2)


@pytest.fixture
def focal_shift():
    return 1e-3


@pytest.fixture
def focal_length():
    return 1.0


def _test_apply(layer):
    assert isinstance(layer.apply(wf), Wavefront)


@pytest.mark.parametrize("focal_length", [None, 1e2])
def test_fft(focal_length, pad):
    _test_apply(FFT(focal_length, pad))


@pytest.mark.parametrize("focal_length", [None, 1e2])
def test_mft(focal_length, npixels, pixel_scale):
    _test_apply(MFT(npixels, pixel_scale, focal_length))


@pytest.mark.parametrize("focal_length", [None, 1e2])
@pytest.mark.parametrize("pixel", [True, False])
def test_shifted_mft(focal_length, npixels, pixel_scale, shift, pixel):
    _test_apply(ShiftedMFT(npixels, pixel_scale, shift, focal_length, pixel))
    with pytest.raises(ValueError):
        ShiftedMFT(npixels, pixel_scale, [1.0], focal_length, True)


@pytest.mark.parametrize("pixel", [True, False])
def test_far_field_fresnel(
    npixels, pixel_scale, focal_length, focal_shift, shift, pixel
):
    _test_apply(
        FarFieldFresnel(
            npixels,
            pixel_scale,
            focal_length,
            focal_shift,
            shift,
            pixel,
        )
    )


def test_angular_spectrum():
    asm_wf = Wavefront(npixels=64, diameter=40.0, wavelength=0.532)
    dx = float(asm_wf.pixel_scale)

    # Standard ASM propagation and band-limiting toggle
    out_bl = AngularSpectrum(z=100.0, pad_width=32, bandlimit=True).apply(
        asm_wf
    )
    out_nobl = AngularSpectrum(z=100.0, pad_width=32, bandlimit=False).apply(
        asm_wf
    )
    assert isinstance(out_bl, Wavefront)
    assert out_bl.plane == "Intermediate"
    assert out_bl.npixels == 64
    assert not np.allclose(out_bl.amplitude, out_nobl.amplitude)

    # CZT resampling
    czt_out = AngularSpectrum(
        z=100.0, pad_width=32, output_dx=dx / 2, output_npixels=32
    ).apply(asm_wf)
    assert czt_out.npixels == 32
    assert np.allclose(czt_out.pixel_scale, dx / 2, atol=1e-6)

    # Validation checks
    with pytest.raises(ValueError):
        AngularSpectrum(z=100.0, pad_width=-1)
    with pytest.raises(ValueError):
        AngularSpectrum(z=100.0, kykx=[1.0])
    with pytest.raises(ValueError):
        AngularSpectrum(z=100.0, shift_yx=[1.0])
