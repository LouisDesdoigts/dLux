import jax.numpy as np
from jax import Array, vmap
import dLux.utils as dlu


__all__ = [
    "FFT",
    "MFT",
    "fresnel_MFT",
    "czt",
    "compute_asm_propagator",
    "asm_propagate",
    "compute_padding_asm",
]


def FFT(
    phasor: Array,
    wavelength: float,
    pixel_scale: float,
    focal_length: float = None,
    pad: int = 2,
    inverse: bool = False,
) -> Array:
    """
    Calculates the Fast Fourier Transform (FFT) of the input phasor.

    Parameters
    ----------
    phasor : Array[complex]
        The input phasor.
    wavelength : float, meters
        The wavelength of the input phasor.
    pixel_scale : float, meters/pixel
        The pixel scale of the input phasor.
    focal_length : float = None
        The focal length of the propagation. If None, the output pixel scale has units
        of radians, else meters.
    pad : int = 2
        The amount to pad the input array by before propagation. Note this function
        does not automatically crop the output.
    inverse : bool = False
        Is this a forward or inverse FFT.

    Returns
    -------
    phasor : Array[complex]
        The propagated phasor.
    """
    npixels = phasor.shape[-1]

    # Calculate the output pixel scale
    fringe_size = wavelength / (pixel_scale * npixels)
    new_pixel_scale = fringe_size / pad
    if focal_length is not None:
        new_pixel_scale *= focal_length

    # Pad the input array
    npixels = (npixels * (pad - 1)) // 2
    phasor = np.pad(phasor, npixels)

    # Perform the FFT
    if inverse:
        phasor = np.fft.fft2(np.fft.ifftshift(phasor)) / phasor.shape[-1]
    else:
        phasor = np.fft.fftshift(np.fft.ifft2(phasor)) * phasor.shape[-1]

    return phasor, new_pixel_scale


def transfer_matrix(
    wavelength: float,
    npixels_in: int,
    pixel_scale_in: float,
    npixels_out: int,
    pixel_scale_out: float,
    shift: float = 0.0,
    focal_length: float = None,
    focal_shift: float = 0.0,
    inverse: bool = False,
) -> Array:
    """
    Calculates the transfer matrix for the MFT.

    Parameters
    ----------
    wavelength : float, meters
        The wavelength of the input phasor.
    npixels_in : int
        The number of pixels in the input plane.
    pixel_scale_in : float, meters/pixel, radians/pixel
        The pixel scale of the input plane.
    npixels_out : int
        The number of pixels in the output plane.
    pixel_scale_out : float, meters/pixel or radians/pixel
        The pixel scale of the output plane.
    shift : float = 0.0
        The shift in the center of the output plane.
    focal_length : float = None
        The focal length of the propagation. If None, the propagation is angular and
        pixel_scale_out is taken in as radians/pixel, else meters/pixel.
    focal_shift: float, meters
        The shift from focus to propagate to. Used for fresnel propagation.
    inverse: bool = False
        Is this a forward or inverse propagation.

    Returns
    -------
    transfer_matrix : Array
        The transfer matrix for the MFT.
    """
    # Get parameters
    fringe_size = wavelength / (pixel_scale_in * npixels_in)

    # Input coordinates
    scale_in = 1.0 / npixels_in
    in_vec = dlu.nd_coords(npixels_in, scale_in, shift * scale_in)

    # Output coordinates
    scale_out = pixel_scale_out / fringe_size
    if focal_length is not None:
        # scale_out /= focal_length
        scale_out /= focal_length + focal_shift
    out_vec = dlu.nd_coords(npixels_out, scale_out, shift * scale_out)

    # Generate transfer matrix
    matrix = 2j * np.pi * np.outer(in_vec, out_vec)
    if inverse:
        matrix *= -1
    return np.exp(matrix)


def calc_nfringes(
    wavelength: float,
    npixels_in: int,
    pixel_scale_in: int,
    npixels_out: int,
    pixel_scale_out: float,
    focal_length: float = None,
    focal_shift: float = 0.0,
) -> Array:
    """
    Calculates the number of fringes in the output plane.

    Parameters
    ----------
    wavelength : float, meters
        The wavelength of the input phasor.
    npixels_in : int
        The number of pixels in the input plane.
    pixel_scale_in : float, meters/pixel, radians/pixel
        The pixel scale of the input plane.
    npixels_out : int
        The number of pixels in the output plane.
    pixel_scale_out : float, meters/pixel or radians/pixel
        The pixel scale of the output plane.
    focal_length : float = None
        The focal length of the propagation. If None, the propagation is angular and
        pixel_scale_out is taken in as radians/pixel, else meters/pixel.
    focal_shift: float, meters
        The shift from focus to propagate to. Used for fresnel propagation.

    Returns
    -------
    nfringes : Array
        The number of fringes in the output plane.
    """
    # Fringe size
    diameter = npixels_in * pixel_scale_in
    fringe_size = wavelength / diameter

    # Output array size
    output_size = npixels_out * pixel_scale_out
    if focal_length is not None:
        output_size /= focal_length + focal_shift

    # Fringe size and number of fringes
    return output_size / fringe_size


def MFT(
    phasor: Array,
    wavelength: float,
    pixel_scale_in: float,
    npixels_out: int,
    pixel_scale_out: float,
    focal_length: float = None,
    shift: Array = np.zeros(2),
    pixel: bool = True,
    inverse: bool = False,
) -> Array:
    """
    Propagates a phasor using a Matrix Fourier Transform (MFT), allowing for output
    pixel scale and a shift to be specified.

    This Soumer et al. 2007 paper describes the MFT: https://arxiv.org/pdf/0711.0368

    Parameters
    ----------
    phasor : Array
        The input phasor.
    wavelength : float, meters
        The wavelength of the input phasor.
    pixel_scale_in : float, meters/pixel, radians/pixel
        The pixel scale of the input plane.
    npixels_out : int
        The number of pixels in the output plane.
    pixel_scale_out : float, meters/pixel or radians/pixel
        The pixel scale of the output plane.
    focal_length : float = None
        The focal length of the propagation. If None, the propagation is angular and
        pixel_scale_out is taken in as radians/pixel, else meters/pixel.
    shift : Array = np.zeros(2)
        The shift in the center of the output plane.
    pixel : bool = True
        Should the shift be taken in units of pixels, or pixel scale.


    Returns
    -------
    phasor : Array
        The propagated phasor.
    """
    # Get parameters
    npixels_in = phasor.shape[-1]
    if not pixel:
        shift /= pixel_scale_out

    # Alias the transfer matrix function
    get_tf_mat = lambda s: transfer_matrix(
        wavelength,
        npixels_in,
        pixel_scale_in,
        npixels_out,
        pixel_scale_out,
        s,
        focal_length,
        0.0,
        inverse,
    )

    # Get transfer matrices and propagate
    x_mat, y_mat = vmap(get_tf_mat)(shift)
    phasor = (y_mat.T @ phasor) @ x_mat

    # Normalise
    nfringes = calc_nfringes(
        wavelength,
        npixels_in,
        pixel_scale_in,
        npixels_out,
        pixel_scale_out,
        focal_length,
    )
    phasor *= np.exp(
        np.log(nfringes) - (np.log(npixels_in) + np.log(npixels_out))
    )

    return phasor


# Move to utils as thinlens?
def quadratic_phase(
    wavelength: float,
    distance: float,
    coordinates: Array,
) -> Array:
    """
    A function to calculate quadratic phase factors, used for fresnel propagation.

    Parameters
    ----------
    wavelength : float, meters
        The wavelength of the input phasor.
    distance : float, meters
        The 'focal distance' of the quadratic lens.
    coordinates : Array
        The coordinates to calculate the phase factors for.

    Returns
    -------
    phase : Array
        The phases for a quadratic lens.
    """
    return np.exp(
        1j * np.pi * np.hypot(*coordinates) ** 2 / (distance * wavelength)
    )


def fresnel_phase_factors(
    wavelength: float,
    npixels_in: int,
    pixel_scale_in: float,
    npixels_out: int,
    pixel_scale_out: float,
    focal_length: float,
    focal_shift: float,
) -> tuple:
    """
    Calculates the phase factors for the Fresnel propagation.

    Parameters
    ----------
    wavelength : float, meters
        The wavelength of the input phasor.
    npixels_in : int
        The number of pixels in the input plane.
    pixel_scale_in : float, meters/pixel, radians/pixel
        The pixel scale of the input plane.
    npixels_out : int
        The number of pixels in the output plane.
    pixel_scale_out : float, meters/pixel or radians/pixel
        The pixel scale of the output plane.
    focal_length : float
        The focal length of the propagation.
    focal_shift: float, meters
        The shift from focus to propagate to.

    Returns
    -------
    first_factor : Array
        The first factor in the fresnel propagation.
    second_factor : Array
        The second factor in the fresnel propagation.
    """
    # Calculate parameters
    prop_dist = focal_length + focal_shift
    input_positions = dlu.pixel_coords(npixels_in, pixel_scale_in)
    output_positions = dlu.pixel_coords(npixels_out, pixel_scale_out)

    # Calculate phase factors
    phase_fn = lambda dist, coords: quadratic_phase(wavelength, dist, coords)
    first_factor = phase_fn(-focal_length, input_positions) * phase_fn(
        prop_dist, input_positions
    )
    second_factor = np.exp(2j * np.pi * prop_dist / wavelength) * phase_fn(
        prop_dist, output_positions
    )

    return first_factor, second_factor


def fresnel_MFT(
    phasor: Array,
    wavelength: float,
    pixel_scale_in: float,
    npixels_out: int,
    pixel_scale_out: float,
    focal_length: float,
    focal_shift: float,
    shift: Array = np.zeros(2),
    pixel: bool = True,
    inverse: bool = False,
) -> Array:
    """
    Propagates the phasor using a Far-Field Fresnel propagation. This allows for psfs
    to be better modelled a few wavelengths from the focal plane.

    NOTE: This does have an 'inverse' parameter, however behaviour is not
    guaranteed to be correct when `inverse=True`.

    Parameters
    ----------
    phasor : Array[complex]
        The input phasor.
    wavelength : float, meters
        The wavelength of the input phasor.
    pixel_scale_in : float, meters/pixel, radians/pixel
        The pixel scale of the input plane.
    npixels_out : int
        The number of pixels in the output plane.
    pixel_scale_out : float, meters/pixel or radians/pixel
        The pixel scale of the output plane.
    focal_length : float
        The focal length of the propagation.
    focal_shift: float, meters
        The shift from focus to propagate to.
    shift : Array = np.zeros(2)
        The shift in the center of the output plane.
    pixel : bool = True
        Should the shift be taken in units of pixels, or pixel scale.
    inverse: bool = False
        Is this a forward or inverse propagation.

    Returns
    -------
    phasor : Array[complex]
        The propagated phasor.
    """
    # Calculate phase factors
    first_factor, second_factor = fresnel_phase_factors(
        wavelength,
        phasor.shape[-1],
        pixel_scale_in,
        npixels_out,
        pixel_scale_out,
        focal_length,
        focal_shift,
    )

    # Propagate
    phasor *= first_factor
    phasor = MFT(
        phasor,
        wavelength,
        pixel_scale_in,
        npixels_out,
        pixel_scale_out,
        focal_length,
        shift,
        pixel,
        inverse,
    )

    phasor *= second_factor
    return phasor


def czt(
    x: Array,
    m: int,
    a: complex,
    w: complex,
    axis: int = -1,
) -> Array:
    """
    Computes the chirp Z-transform (CZT) using Bluestein's algorithm.

    Evaluates the Z-transform of `x` at `m` points along a complex spiral
    defined by starting point `a` and step ratio `w`. Implemented in pure
    `jax.numpy` for `jax.jit` and `jax.grad` compatibility.

    Ported from chromatix (https://github.com/chromatix-team/chromatix).

    Parameters
    ----------
    x : Array
        The input signal.
    m : int
        The number of output samples.
    a : complex
        The starting point on the complex plane.
    w : complex
        The ratio between successive evaluation points.
    axis : int = -1
        The axis along which to compute the CZT.

    Returns
    -------
    y : Array
        The chirp Z-transform of `x`.
    """
    n_in = x.shape[axis]
    n_czt = m + n_in - 1
    k = np.arange(n_czt)
    wk2 = w ** (k**2 / 2)
    Awk2 = a ** (-k[:n_in]) * wk2[:n_in]
    Fwk2 = np.fft.fft(1 / np.hstack((wk2[n_in - 1 : 0 : -1], wk2[:m])), n_czt)
    wk2 = wk2[:m]
    x = np.moveaxis(x, axis, -1)
    y = np.fft.ifft(np.fft.fft(x * Awk2, n_czt, axis=-1) * Fwk2, axis=-1)
    y = y[..., n_in - 1 : n_in + m - 1] * wk2
    return np.moveaxis(y, -1, axis)


def compute_asm_propagator(
    npixels: int,
    pixel_scale: float,
    wavelength: float,
    z: float,
    n: float = 1.0,
    kykx: Array = None,
    bandlimit: bool = False,
    shift_yx: Array = None,
    remove_evanescent: bool = False,
) -> Array:
    """
    Computes the exact angular spectrum method (ASM) transfer function:

        H(fx, fy) = exp(i 2pi z n/lam * sqrt(1 - (lam/n)^2 (fx^2 + fy^2)))

    Ported from chromatix (https://github.com/chromatix-team/chromatix).

    Parameters
    ----------
    npixels : int
        The field size in pixels (square).
    pixel_scale : float, meters/pixel
        The spatial sampling interval.
    wavelength : float, meters
        The wavelength of the field.
    z : float, meters
        The propagation distance. Negative values propagate backward.
    n : float = 1.0
        The refractive index of the medium.
    kykx : Array = None
        Off-axis wave vector `[ky, kx]` in cycles/meter. Shifts the transfer
        function centre in frequency space.
    bandlimit : bool = False
        Whether to apply the band-limiting filter (Matsushima & Shimobaba
        2009; Matsushima 2010).
    shift_yx : Array = None
        Output-plane shift `[y, x]` in meters, encoded as a linear phase ramp.
        Only applied on the non-CZT path (CZT handles shifts via its
        evaluation bounds).
    remove_evanescent : bool = False
        If True, zero out evanescent modes (`kernel <= 0`). If False, retain
        evanescent waves with exponential decay via a complex square root.

    Returns
    -------
    H : Array
        Transfer function in `ifftshift` layout, ready for multiplication with
        `fft2(phasor)`.
    """
    kykx = np.zeros(2) if kykx is None else np.asarray(kykx, dtype=float)
    shift_yx = (
        np.zeros(2) if shift_yx is None else np.asarray(shift_yx, dtype=float)
    )

    # Centred frequency grid (cycles / meter)
    freqs = np.fft.fftshift(np.fft.fftfreq(npixels)) / pixel_scale
    FY, FX = np.meshgrid(freqs, freqs, indexing="ij")
    f_grid = np.stack([FY, FX], axis=-1)

    # Kernel argument: 1 - (lam / n)^2 * ((fy - ky)^2 + (fx - kx)^2)
    f_shifted = f_grid - kykx
    kernel = 1 - (wavelength / n) ** 2 * np.sum(f_shifted**2, axis=-1)

    if remove_evanescent:
        # Guard sqrt(0) so reverse-mode gradients remain finite
        safe_kernel = np.where(kernel > 0.0, kernel, 1.0)
        delay = np.where(kernel > 0.0, np.sqrt(safe_kernel), 0.0)
    else:
        delay = np.sqrt(kernel.astype(complex))

    # Full propagation phase including linear output-plane shift
    out_shift = 2 * np.pi * np.sum(f_grid * shift_yx, axis=-1)
    phase = 2 * np.pi * (np.abs(z) * n / wavelength) * delay + out_shift
    H_pos = np.exp(1j * phase)
    H = np.where(z >= 0, H_pos, np.conj(H_pos))

    if remove_evanescent:
        H = np.where(kernel > 0.0, H, 0.0)

    # Band-limiting filter (Matsushima & Shimobaba 2009; Matsushima 2010)
    if bandlimit:
        extent = npixels * pixel_scale
        df = 1.0 / extent
        k_lim_p = ((shift_yx + 1 / (2 * df)) ** (-2) * z**2 + 1) ** (
            -0.5
        ) / wavelength
        k_lim_n = ((shift_yx - 1 / (2 * df)) ** (-2) * z**2 + 1) ** (
            -0.5
        ) / wavelength
        k0 = 0.5 * (
            np.sign(shift_yx + extent) * k_lim_p
            + np.sign(shift_yx - extent) * k_lim_n
        )
        k_max = 0.5 * (
            np.sign(shift_yx + extent) * k_lim_p
            - np.sign(shift_yx - extent) * k_lim_n
        )
        H_filt = np.abs(f_grid - k0) <= k_max
        H = H * (H_filt[..., 0] * H_filt[..., 1])

    return np.fft.ifftshift(H)


def asm_propagate(
    phasor: Array,
    wavelength: float,
    pixel_scale: float,
    z: float,
    n: float = 1.0,
    pad_width: int = 0,
    bandlimit: bool = True,
    remove_evanescent: bool = False,
    kykx: Array = None,
    shift_yx: Array = None,
    output_dx: float = None,
    output_npixels: int = None,
    use_czt: bool = True,
) -> tuple:
    """
    Propagates a complex field using the angular spectrum method (ASM).

    Supports standard, band-limited, off-axis, shifted, and scaled free-space
    propagation. When `output_dx` or `output_npixels` is provided (and
    `use_czt=True`), the chirp Z-transform resamples the output plane.

    Ported from chromatix (https://github.com/chromatix-team/chromatix).

    Parameters
    ----------
    phasor : Array[complex]
        The input complex field (square, 2D).
    wavelength : float, meters
        The wavelength of the field.
    pixel_scale : float, meters/pixel
        The input pixel scale.
    z : float, meters
        The propagation distance. Negative values propagate backward.
    n : float = 1.0
        The refractive index of the medium.
    pad_width : int = 0
        Zero-padding per side in pixels.
    bandlimit : bool = True
        Whether to apply the band-limiting filter.
    remove_evanescent : bool = False
        Whether to clamp evanescent waves to zero.
    kykx : Array = None
        Off-axis wave vector `[ky, kx]` in cycles/meter.
    shift_yx : Array = None
        Output-plane shift `[y, x]` in meters.
    output_dx : float = None, meters/pixel
        Output pixel scale. Activates CZT resampling when `use_czt=True`.
    output_npixels : int = None
        Output size in pixels (square). Defaults to the input size.
    use_czt : bool = True
        Whether to use CZT resampling when `output_dx` or `output_npixels` is
        specified.

    Returns
    -------
    phasor : Array[complex]
        The propagated field.
    pixel_scale_out : Array
        The output pixel scale.
    """
    npixels_in = phasor.shape[-1]
    shift_yx = (
        np.zeros(2) if shift_yx is None else np.asarray(shift_yx, dtype=float)
    )

    # Only use CZT when output resampling is requested
    use_czt = use_czt and (output_dx is not None or output_npixels is not None)

    if pad_width > 0:
        phasor = np.pad(phasor, pad_width)
    npix = phasor.shape[-1]

    propagator = compute_asm_propagator(
        npix,
        pixel_scale,
        wavelength,
        z,
        n,
        kykx=kykx,
        bandlimit=bandlimit,
        shift_yx=None if use_czt else shift_yx,
        remove_evanescent=remove_evanescent,
    )

    if not use_czt:
        phasor = np.fft.ifft2(np.fft.fft2(phasor) * propagator)
        if pad_width > 0:
            phasor = phasor[pad_width:-pad_width, pad_width:-pad_width]
        return phasor, np.asarray(pixel_scale, float)

    # CZT output resampling
    out_dx = np.asarray(
        pixel_scale if output_dx is None else output_dx, dtype=float
    )
    out_n = npixels_in if output_npixels is None else int(output_npixels)
    in_extent = npix * pixel_scale
    alpha = out_dx * in_extent

    # Forward FFT into centred spectrum
    phasor = np.fft.fftshift(
        propagator * np.fft.fft2(np.fft.ifftshift(phasor))
    )

    # Output spatial bounds and centering phase indices
    half = out_n / 2.0
    limits_min = shift_yx - half * out_dx
    limits_max = shift_yx + (half - 1) * out_dx
    center = (out_n - 1) // 2
    out_idx = np.arange(out_n)

    # CZT along each spatial axis
    for d, ax in enumerate((-2, -1)):
        a_czt = np.exp(-1j * 2 * np.pi / in_extent * limits_min[d])
        w_czt = np.exp(
            1j
            * 2
            * np.pi
            / in_extent
            * (limits_max[d] - limits_min[d])
            / (out_n - 1)
        )
        phasor = czt(phasor, m=out_n, a=a_czt, w=w_czt, axis=ax)

        # Centering modulation
        phasor = np.moveaxis(phasor, ax, -1)
        C = w_czt ** (-center * out_idx) * a_czt**center
        phasor = np.moveaxis(phasor * C, -1, ax)

    # Normalise
    phasor /= alpha**2
    return phasor, out_dx


def compute_padding_asm(
    npixels: int,
    wavelength: float,
    pixel_scale: float,
    z: float,
) -> int:
    """
    Estimates zero-padding per side for ASM propagation.

    Based on the Fresnel number and the sampling constraint `dx > lam / 2`
    (Goodman).

    Ported from chromatix (https://github.com/chromatix-team/chromatix).

    Parameters
    ----------
    npixels : int
        The field size in pixels.
    wavelength : float, meters
        The wavelength of the field.
    pixel_scale : float, meters/pixel
        The spatial sampling interval.
    z : float, meters
        The propagation distance.

    Returns
    -------
    pad_width : int
        Number of pixels to pad per side.
    """
    D = npixels * pixel_scale
    Nf = np.maximum((D / 2) ** 2 / (wavelength * np.abs(z)), 1e-10)
    Q = 2 * np.maximum(1.0, npixels / (4 * Nf))
    scale = wavelength / (2 * pixel_scale)
    Q = Q / np.sqrt(np.maximum(1 - scale**2, 1e-10))
    N = int(np.ceil((Q * npixels) / 2) * 2)
    return (N - npixels + 1) // 2
