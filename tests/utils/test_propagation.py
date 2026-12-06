import jax
import pytest
from jax import numpy as np, config
from scipy.special import fresnel as scipy_fresnel

config.update("jax_debug_nans", True)

from dLux.utils import propagation as propagation_utils


# ============================================================================
# Fixtures
# ============================================================================
@pytest.fixture
def phasor():
    return np.ones((32, 32), dtype=complex)


@pytest.fixture
def wavelength():
    return 1.0


@pytest.fixture
def pixel_scale():
    return 0.1


@pytest.fixture
def focal_length():
    return 2.0


@pytest.fixture
def npixels_in():
    return 32


@pytest.fixture
def npixels_out():
    return 16


@pytest.fixture
def pixel_scale_out():
    return 0.05


@pytest.fixture
def shift():
    return np.array([1.0, -2.0])


# ============================================================================
# Tests for FFT
# ============================================================================
class TestFFT:
    """Tests for FFT-based propagation."""

    @pytest.mark.parametrize("inverse", [True, False])
    def test_output_shape(
        self,
        phasor,
        wavelength,
        pixel_scale,
        focal_length,
        npixels_in,
        inverse,
    ):
        """Padding scales the FFT output dimensions by the pad factor."""
        result, _ = propagation_utils.FFT(
            phasor, wavelength, pixel_scale, focal_length, pad=2, inverse=inverse
        )
        assert result.shape == (2 * npixels_in, 2 * npixels_in)

    def test_round_trip_no_padding(self, phasor, wavelength, pixel_scale):
        """Forward then inverse FFT recovers the input when no padding is used."""
        forward, _ = propagation_utils.FFT(
            phasor,
            wavelength,
            pixel_scale,
            focal_length=None,
            pad=1,
            inverse=False,
        )
        recovered, _ = propagation_utils.FFT(
            forward,
            wavelength,
            pixel_scale,
            focal_length=None,
            pad=1,
            inverse=True,
        )
        assert np.allclose(recovered, phasor, rtol=1e-6, atol=1e-6)


# ============================================================================
# Tests for MFT
# ============================================================================
class TestMFT:
    """Tests for matrix Fourier transform propagation."""

    @pytest.mark.parametrize(
        "focal_length,inverse,pixel",
        [
            (2.0, True, True),
            (2.0, False, True),
            (2.0, True, False),
            (2.0, False, False),
            (None, True, True),
            (None, False, True),
            (None, True, False),
            (None, False, False),
        ],
    )
    def test_output_shape_and_finiteness(
        self,
        phasor,
        wavelength,
        pixel_scale,
        npixels_out,
        pixel_scale_out,
        shift,
        focal_length,
        pixel,
        inverse,
    ):
        """MFT returns a finite array with the requested output shape."""
        result = propagation_utils.MFT(
            phasor,
            wavelength,
            pixel_scale,
            npixels_out,
            pixel_scale_out,
            focal_length,
            shift,
            pixel=pixel,
            inverse=inverse,
        )
        assert not np.isnan(result).any()
        assert result.shape == (npixels_out, npixels_out)

    def test_shift_units_are_consistent(
        self,
        phasor,
        wavelength,
        pixel_scale,
        npixels_out,
        pixel_scale_out,
        focal_length,
        shift,
    ):
        """
        Pixel and physical-unit shifts produce the same result when scaled consistently.
        """
        by_pixels = propagation_utils.MFT(
            phasor,
            wavelength,
            pixel_scale,
            npixels_out,
            pixel_scale_out,
            focal_length,
            shift,
            pixel=True,
            inverse=False,
        )
        by_scale = propagation_utils.MFT(
            phasor,
            wavelength,
            pixel_scale,
            npixels_out,
            pixel_scale_out,
            focal_length,
            shift * pixel_scale_out,
            pixel=False,
            inverse=False,
        )
        assert np.allclose(by_pixels, by_scale, rtol=1e-6, atol=1e-6)


@pytest.fixture
def asm_params():
    """Physical parameters for ASM tests (micrometer-scale Fresnel regime)."""
    return dict(diameter=40.0, z=100.0, wavelength=0.532, n=1.33)


def _analytical_square_aperture(x_grid, z, width, wavelength, n):
    """Closed-form Fresnel diffraction of a square aperture (Goodman ch. 4)."""
    Nf = (width / 2) ** 2 / (wavelength / n * z)

    def _fresnel_1d(x):
        Sm, Cm = scipy_fresnel(np.sqrt(2 * Nf) * (1 - 2 * x / width))
        Sp, Cp = scipy_fresnel(np.sqrt(2 * Nf) * (1 + 2 * x / width))
        return (1 / np.sqrt(2)) * (Cm + Cp) + (1j / np.sqrt(2)) * (Sm + Sp)

    field = (
        np.exp(1j * 2 * np.pi * z * n / wavelength)
        / 1j
        * _fresnel_1d(x_grid[..., 0])
        * _fresnel_1d(x_grid[..., 1])
    )
    return field / width


@pytest.fixture
def square_aperture_reference(asm_params):
    """Square aperture phasor and its analytical Fresnel intensity."""
    npix = 256
    diameter = asm_params["diameter"]
    dx = diameter / npix
    coords = np.linspace(-(npix - 1) / 2, (npix - 1) / 2, npix) * dx
    Y, X = np.meshgrid(coords, coords, indexing="ij")
    x_grid = np.stack([Y, X], axis=-1)

    aperture = ((np.abs(Y) < diameter / 2) & (np.abs(X) < diameter / 2)).astype(
        complex
    ) / diameter
    analytical = _analytical_square_aperture(
        x_grid,
        asm_params["z"],
        diameter,
        asm_params["wavelength"],
        asm_params["n"],
    )
    return aperture, dx, np.abs(np.asarray(analytical)) ** 2


# ============================================================================
# Tests for CZT and ASM
# ============================================================================
class TestCZT:
    """Tests for chirp Z-transform utility."""

    def test_shapes_jit_and_dft_equivalence(self):
        """Verify CZT output shapes, axis handling, JIT, and DFT equivalence."""
        a, w = np.exp(-1j * 0.1), np.exp(1j * 0.01)

        assert propagation_utils.czt(
            np.ones(64, dtype=complex), m=32, a=a, w=w
        ).shape == (32,)
        assert propagation_utils.czt(
            np.ones((8, 64), dtype=complex), m=32, a=a, w=w, axis=-1
        ).shape == (8, 32)

        y_jit = jax.jit(lambda x: propagation_utils.czt(x, m=16, a=a, w=w))(
            np.ones(32, dtype=complex)
        )
        assert y_jit.shape == (16,)

        # Special case a=1, w=exp(-2j*pi/N) reproduces the standard DFT
        N = 64
        x = np.sin(np.linspace(0, 2 * np.pi, N)) + 0j
        y_czt = propagation_utils.czt(
            x, m=N, a=np.complex64(1.0), w=np.exp(-2j * np.pi / N)
        )
        assert np.allclose(y_czt, np.fft.fft(x), atol=1e-4)


class TestASM:
    """Tests for angular spectrum method propagation."""

    def test_propagator_properties(self, asm_params):
        """Verify ASM transfer function properties and symmetries."""
        npix = 64
        dx = 0.156
        wl = asm_params["wavelength"]
        z = asm_params["z"]

        H = propagation_utils.compute_asm_propagator(npix, wl, dx, z)
        assert H.shape == (npix, npix)

        # Propagating modes are unit-magnitude and evanescent modes are zeroed
        H_no_evan = propagation_utils.compute_asm_propagator(
            npix, wl, dx, z, remove_evanescent=True
        )
        propagating = np.abs(H_no_evan) > 0.5
        assert propagating.any() and (~propagating).any()
        assert np.allclose(np.abs(H_no_evan[propagating]), 1.0, atol=1e-5)
        assert np.allclose(np.abs(H_no_evan[~propagating]), 0.0, atol=1e-6)

        # Band-limiting suppresses high-frequency modes
        H_bl = propagation_utils.compute_asm_propagator(npix, wl, dx, z, bandlimit=True)
        assert np.sum(np.abs(H_bl) > 1e-6) <= np.sum(np.abs(H) > 1e-6)

        # Large off-axis shift (> extent/2) shifts passband strictly to positive fx
        large_shift = np.array([0.0, 0.75 * npix * dx])
        H_shifted = np.fft.fftshift(
            propagation_utils.compute_asm_propagator(
                npix, wl, dx, z, bandlimit=True, shift_yx=large_shift
            )
        )
        freqs = np.fft.fftshift(np.fft.fftfreq(npix)) / dx
        assert np.allclose(H_shifted[:, freqs < 0], 0.0)
        assert np.any(np.abs(H_shifted[:, freqs > 0]) > 0.5)

        # Zero propagation distance is the identity transfer function
        H_zero = propagation_utils.compute_asm_propagator(npix, wl, dx, 0.0)
        assert np.allclose(H_zero, 1.0, atol=1e-5)

        # Backward propagation is the complex conjugate of forward propagation
        H_bwd = propagation_utils.compute_asm_propagator(npix, wl, dx, -z)
        assert np.allclose(H_bwd, np.conj(H), atol=1e-5)

    @pytest.mark.parametrize(
        "output_dx, output_npixels, expected_shape",
        [
            (None, None, (64, 64)),
            (0.156 / 4, None, (64, 64)),
            (0.05, 32, (32, 32)),
        ],
    )
    def test_output_shape_and_pixel_scale(
        self, asm_params, output_dx, output_npixels, expected_shape
    ):
        """Verify ASM output shape and pixel scale for standard and CZT paths."""
        dx = 0.156
        field = np.ones((64, 64), dtype=complex)
        out, ps = propagation_utils.asm_propagate(
            field,
            asm_params["wavelength"],
            dx,
            asm_params["z"],
            pad_width=32,
            output_dx=output_dx,
            output_npixels=output_npixels,
            use_czt=True,
        )
        assert out.shape == expected_shape
        expected_dx = dx if output_dx is None else output_dx
        assert np.allclose(ps, expected_dx, atol=1e-6)

    @pytest.mark.parametrize("output_dx", [None, 0.156 / 2])
    def test_jit_and_grad(self, asm_params, output_dx):
        """Verify JIT and reverse-mode autodiff on both FFT and CZT paths."""
        field = np.ones((64, 64), dtype=complex)

        def loss(p):
            out, _ = propagation_utils.asm_propagate(
                p,
                asm_params["wavelength"],
                0.156,
                asm_params["z"],
                pad_width=16,
                output_dx=output_dx,
            )
            return np.sum(np.abs(out) ** 2).real

        val = jax.jit(loss)(field)
        grad = jax.grad(loss)(field)
        assert np.isfinite(val)
        assert grad.shape == field.shape
        assert np.all(np.isfinite(grad))

    def test_compute_padding_asm(self, asm_params):
        """Verify padding heuristic is positive, symmetric in z, and monotonic."""
        npix = 256
        dx = asm_params["diameter"] / npix
        wl = asm_params["wavelength"]
        z = asm_params["z"]

        pad_near = propagation_utils.compute_padding_asm(npix, wl, dx, z)
        pad_neg = propagation_utils.compute_padding_asm(npix, wl, dx, -z)
        pad_far = propagation_utils.compute_padding_asm(npix, wl, dx, 10 * z)

        assert isinstance(pad_near, int) and pad_near > 0
        assert pad_neg == pad_near
        assert pad_far >= pad_near

    @pytest.mark.parametrize(
        "bandlimit, remove_evanescent",
        [(True, False), (False, False), (False, True)],
    )
    def test_analytical_square_aperture(
        self, asm_params, square_aperture_reference, bandlimit, remove_evanescent
    ):
        """ASM square-aperture diffraction should match Goodman ch. 4 (<2% MSE)."""
        aperture, dx, intensity_ref = square_aperture_reference
        pad_width = aperture.shape[0] // 2

        out, _ = propagation_utils.asm_propagate(
            aperture,
            asm_params["wavelength"],
            dx,
            asm_params["z"],
            n=asm_params["n"],
            pad_width=pad_width,
            bandlimit=bandlimit,
            remove_evanescent=remove_evanescent,
        )
        intensity_num = np.abs(out) ** 2
        rel_mse = float(
            np.mean((intensity_ref - intensity_num) ** 2) / np.mean(intensity_ref**2)
        )
        assert rel_mse < 2e-2, f"Relative MSE {rel_mse:.4e} exceeds 2% threshold"
