"""Optical-layer propagators for FFT, MFT, and angular spectrum propagation."""

from __future__ import annotations

import jax.numpy as np
from jax import Array

from .optical_layers import OpticalLayer
from ..wavefronts import Wavefront
from ..coordinates import CoordSpec

__all__ = ["MFT", "FFT", "AngularSpectrum"]


class Propagator(OpticalLayer):
    """
    Base propagator class, instantiating the focal_length attribute.

    ??? abstract "UML"
        ![UML](../assets/uml/Propagator.png)

    Attributes
    ----------
    focal_length : float
        The effective focal length of the focusing optic this class represents. Note if
        `focal_length` is None, pixel_scales are assumed to be in radians/pixel, else
        meters/pixel.
    inverse: bool
        If False, propagate forward through the system. If True, propagate backward
        through the system.
    """

    focal_length: float | None
    inverse: bool

    def __init__(
        self: Propagator, focal_length: float | None = None, inverse: bool = False
    ):
        """
        Parameters
        ----------
        focal_length : float = None
            The effective focal length of the focusing optic this class represents. Note
            if `focal_length` is None, pixel_scales are assumed to be in radians/pixel,
            else meters/pixel.
        inverse : bool = False
            If False, propagate forward through the system. If True, propagate
            backward through the system.
        """
        super().__init__()

        if focal_length is not None:
            focal_length = np.asarray(focal_length, float)
        self.focal_length = focal_length
        self.inverse = bool(inverse)


class FFT(Propagator):
    """
    Propagates a `Wavefront` using the FFT algorithm.

    ??? abstract "UML"
        ![UML](../assets/uml/FFT.png)

    Attributes
    ----------
    focal_length : float
        The focal_length of the lens/mirror this propagator represents. If None, the
        output pixel_scale has units radians/pixel, else meters/pixels.
    inverse: bool
        If False, propagate forward through the system. If True, propagate backward
        through the system.
    pad : int
        The zero-padding factor to apply to the `Wavefront` before propagation. In
        general, this should be greater than 2 to avoid aliasing.
    crop : int
        The cropping factor to apply to the `Wavefront` after propagation. In general,
        this should only be applied after a corresponding padding factor has been
        applied to avoid aliasing.
    """

    pad: int
    crop: int
    center: bool

    def __init__(
        self: FFT,
        focal_length: float = None,
        inverse: bool = False,
        pad: int = 1,
        crop: int = 1,
        center: bool = True,
    ):
        """
        Parameters
        ----------
        focal_length : float = None
            The focal_length of the lens/mirror this propagator represents. If None, the
            output pixel_scale has units radians/pixel, else meters/pixels.
        inverse: bool = False
            If False, propagate forward through the system. If True, propagate
            backward through the system.
        pad : int = 1
            The zero-padding factor to apply to the `Wavefront` before propagation. In
            general, this should be greater than 2 to avoid aliasing.
        crop : int = 1
            The cropping factor to apply to the `Wavefront` after propagation. In
            general, this should only be applied after a corresponding padding factor
            has been applied to avoid aliasing.
        center : bool = True
            If True, the output coordinates are centered at 0. If False, output
            coordinates use the default transform convention.
        """
        super().__init__(focal_length=focal_length, inverse=inverse)
        self.pad = int(pad)
        self.crop = int(crop)
        self.center = bool(center)

    def __call__(self: FFT, wavefront: Wavefront) -> Wavefront:
        """
        Applies the layer to the wavefront.

        Parameters
        ----------
        wavefront : Wavefront
            The wavefront to operate on.

        Returns
        -------
        wavefront : Wavefront
            The transformed wavefront.
        """
        if self.center:
            spec = CoordSpec(c=0.0)
        else:
            spec = None
        size_out = wavefront.npixels * self.pad // self.crop
        return wavefront.propagate_FFT(
            pad=self.pad,
            focal_length=self.focal_length,
            inverse=self.inverse,
            spec_out=spec,
        ).resize(size_out)


class MFT(Propagator):
    """
    Propagates a `Wavefront` using the MFT algorithm, allowing for the pixel_scale and
    number of pixels to be specified in the output plane.

    ??? abstract "UML"
        ![UML](../assets/uml/MFT.png)

    Attributes
    ----------
    npixels : int
        The number of pixels in the output plane.
    pixel_scale : float, meters/pixel or radians/pixel
        The pixel scale in the output plane. Has units of radians/pixel if focal_length
        is None, else meters/pixel.
    focal_length : float, meters
        The focal_length of the lens/mirror this propagator represents. If None, the
        output pixel_scale has units radians/pixel, else meters/pixels.
    inverse: bool
        If False, propagate forward through the system. If True, propagate backward
        through the system.
    """

    npixels: int
    pixel_scale: float

    def __init__(
        self: MFT,
        npixels: int,
        pixel_scale: float,
        focal_length: float = None,
        inverse: bool = False,
    ):
        """
        Parameters
        ----------
        npixels : int
            The number of pixels in the output plane.
        pixel_scale : float, meters/pixel or radians/pixel
            The pixel scale in the output plane. Has units of radians/pixel if
            focal_length is None, else meters/pixel.
        focal_length : float = None, meters
            The focal_length of the lens/mirror this propagator represents. If None,
            the output pixel_scale has units radians/pixel, else meters/pixels.
        inverse: bool = False
            If False, propagate forward through the system. If True, propagate
            backward through the system.
        """
        super().__init__(focal_length=focal_length, inverse=inverse)

        self.pixel_scale = np.asarray(pixel_scale, float)
        self.npixels = int(npixels)

    def __call__(self: MFT, wavefront: Wavefront) -> Wavefront:
        """
        Applies the layer to the wavefront.

        Parameters
        ----------
        wavefront : Wavefront
            The wavefront to operate on.

        Returns
        -------
        wavefront : Wavefront
            The transformed wavefront.
        """
        return wavefront.propagate(
            npixels=self.npixels,
            pixel_scale=self.pixel_scale,
            focal_length=self.focal_length,
            inverse=self.inverse,
        )


class AngularSpectrum(OpticalLayer):
    """
    Propagates a `Wavefront` using the exact angular spectrum method (ASM).

    Unlike `FFT` and `MFT`, which model lens-based Fourier transforms between pupil and
    focal planes, `AngularSpectrum` performs free-space propagation over a physical
    distance `z` without the paraxial/Fresnel approximation. Supports band-limiting
    (Matsushima & Shimobaba 2009), off-axis propagation, output-plane shifting, and
    CZT-based resampling.

    Attributes
    ----------
    z : float, meters
        The propagation distance. Negative values propagate backward.
    n : float
        The refractive index of the medium.
    pad_width : int
        Zero-padding per side in pixels.
    bandlimit : bool
        Whether to apply the band-limiting filter to suppress aliasing.
    remove_evanescent : bool
        If True, clamp evanescent waves to zero.
    kykx : Array | None
        Off-axis wave vector `[ky, kx]` in cycles/meter.
    shift_yx : Array | None
        Output-plane shift `[y, x]` in meters.
    output_dx : float | None, meters/pixel
        Output pixel scale. Activates CZT resampling when `use_czt=True`.
    output_npixels : int | None
        Output size in pixels (square). Defaults to the input size.
    spec_out : CoordSpec | None
        Optional output coordinate specification. Cannot be combined with `output_dx`
        or `output_npixels`.
    use_czt : bool
        Whether to use CZT resampling when output sampling is specified.
    """

    z: float
    n: float
    pad_width: int
    bandlimit: bool
    remove_evanescent: bool
    kykx: Array | None
    shift_yx: Array | None
    output_dx: float | None
    output_npixels: int | None
    spec_out: CoordSpec | None
    use_czt: bool

    def __init__(
        self: AngularSpectrum,
        z: float,
        n: float = 1.0,
        pad_width: int = 0,
        bandlimit: bool = True,
        remove_evanescent: bool = False,
        kykx: Array | None = None,
        shift_yx: Array | None = None,
        output_dx: float | None = None,
        output_npixels: int | None = None,
        spec_out: CoordSpec | None = None,
        use_czt: bool = True,
    ):
        """
        Parameters
        ----------
        z : float, meters
            The propagation distance. Negative values propagate backward.
        n : float = 1.0
            The refractive index of the medium.
        pad_width : int = 0
            Zero-padding per side in pixels.
        bandlimit : bool = True
            Whether to apply the band-limiting filter.
        remove_evanescent : bool = False
            If True, clamp evanescent waves to zero.
        kykx : Array | None = None
            Off-axis wave vector `[ky, kx]` in cycles/meter.
        shift_yx : Array | None = None
            Output-plane shift `[y, x]` in meters.
        output_dx : float | None = None, meters/pixel
            Output pixel scale. Activates CZT resampling when `use_czt=True`.
        output_npixels : int | None = None
            Output size in pixels (square). Defaults to the input size.
        spec_out : CoordSpec | None = None
            Optional output coordinate specification. Cannot be combined with
            `output_dx` or `output_npixels`.
        use_czt : bool = True
            Whether to use CZT resampling when output sampling is specified.
        """
        super().__init__()
        self.z = np.asarray(z, float)
        self.n = np.asarray(n, float)
        self.pad_width = int(pad_width)
        if self.pad_width < 0:
            raise ValueError(f"pad_width must be non-negative, got {self.pad_width}.")

        if spec_out is not None and (
            output_dx is not None or output_npixels is not None
        ):
            raise ValueError(
                "Cannot specify both spec_out and output_dx or output_npixels."
            )

        self.bandlimit = bool(bandlimit)
        self.remove_evanescent = bool(remove_evanescent)

        if kykx is not None:
            kykx = np.asarray(kykx, dtype=float)
            if kykx.shape != (2,):
                raise ValueError(f"kykx must have shape (2,), got {kykx.shape}.")
        self.kykx = kykx

        if shift_yx is not None:
            shift_yx = np.asarray(shift_yx, dtype=float)
            if shift_yx.shape != (2,):
                raise ValueError(
                    f"shift_yx must have shape (2,), got {shift_yx.shape}."
                )
        self.shift_yx = shift_yx

        self.output_dx = None if output_dx is None else np.asarray(output_dx, float)
        self.output_npixels = None if output_npixels is None else int(output_npixels)
        self.spec_out = spec_out
        self.use_czt = bool(use_czt)

    def __call__(self: AngularSpectrum, wavefront: Wavefront) -> Wavefront:
        """
        Applies the layer to the wavefront.

        Parameters
        ----------
        wavefront : Wavefront
            The wavefront to operate on.

        Returns
        -------
        wavefront : Wavefront
            The propagated wavefront.
        """
        return wavefront.propagate_ASM(
            z=self.z,
            n=self.n,
            pad_width=self.pad_width,
            bandlimit=self.bandlimit,
            remove_evanescent=self.remove_evanescent,
            kykx=self.kykx,
            shift_yx=self.shift_yx,
            output_dx=self.output_dx,
            output_npixels=self.output_npixels,
            spec_out=self.spec_out,
            use_czt=self.use_czt,
        )
