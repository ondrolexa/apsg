import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np

from apsg.config import apsg_conf
from apsg.feature import feature_from_json
from apsg.feature._container import (
    ArcSet,
    ConeSet,
    EllipsoidSet,
    FaultSet,
    FeatureSet,
    FoliationSet,
    LineationSet,
    PairSet,
    Stress3Set,
    Vector3Set,
)
from apsg.feature._geodata import Arc, Cone, Fault, Foliation, Lineation, Pair
from apsg.feature._tensor3 import Stress3, Tensor3
from apsg.math._vector import Vector3
from apsg.plotting._confidence import confidence_curve
from apsg.plotting._layout import (
    CornerInsetLocator,
    FigureLayout,
    check_legend_position,
)
from apsg.plotting._plot_artists import StereoNetArtistFactory
from apsg.plotting._stereo_engine import rotation_from_axis_angle
from apsg.plotting._stereo_engine._utils import _as_vectors, _ring_contains
from apsg.plotting._stereogrid import StereoGrid
from apsg.plotting._styles import StereoNetStyle

__all__ = ["StereoNet", "quicknet", "rotation_from_axis_angle"]


def _kind_to_projection(kind):
    """Resolve a ``kind`` config value to a registered matplotlib projection
    name ("schmidt" or "wulff")."""
    kind = str(kind).lower()
    if kind in ("equal-area", "schmidt", "earea"):
        return "schmidt"
    elif kind in ("equal-angle", "wulff", "eangle"):
        return "wulff"
    raise TypeError("Only 'Equal-area' and 'Equal-angle' implemented")


# Tilt axis of the nudge in ``_quadrant_arcs``: generic, so that no round-number
# orientation is parallel to it (which would leave that orientation unmoved).
_NUDGE_AXIS = Vector3(0.5, 0.3, 0.8124)


def _quadrant_arcs(fol, lin, axis):
    """Return ``(arcset, outside)`` for the two nodal planes with poles `fol` and `lin`.

    The arcs trace both planes, each once, so the filled polygon is one of the two
    colour classes of the four quadrants. ``outside`` is the ``region`` of
    ``StereoNet.arc(kind="filled")`` for which the polygon contains `axis` (which,
    like its antipode, is in the same class).
    """
    fol, lin, axis = Foliation(fol), Lineation(lin), Vector3(axis)
    poles = (abs(fol.z), abs(lin.z))
    # The fill cannot resolve a ring through the projection's singular point (a
    # vertical nodal plane) or lying on the primitive circle (a horizontal one), and
    # an axis exactly on the horizon or at the nadir has no well defined side: nudge
    # everything by an invisible 0.001 degree.
    if (
        min(poles) < 1e-9
        or max(poles) > 1 - 1e-9
        or abs(axis.z) < 1e-9
        or abs(axis.z) > 1 - 1e-9
    ):
        fol, lin, axis = (v.rotate(_NUDGE_AXIS, 1e-3) for v in (fol, lin, axis))
    a = fol**lin
    arcs = ArcSet(
        [
            Arc(a, lin),
            Arc(lin, a, short=False),
            Arc(a, fol, short=False),
            Arc(fol, a),
        ]
    )
    ring = _as_vectors([np.asarray(v) for arc in arcs for v in arc.path()])
    t = np.asarray(axis)
    inside = _ring_contains(ring, t if t[2] >= 0 else -t)
    return arcs, not inside


def _dihedra_arcs(fault):
    """Return ``(arcset, outside)`` for the extensional dihedra of ``fault``: the
    quadrants between the fault plane and the auxiliary plane that contain the T axis."""
    return _quadrant_arcs(fault.fol, fault.lin, fault.t)


def _beachball_arcs(stress):
    """Return ``(arcset, outside)`` for the beach ball of a stress tensor: the
    quadrants between the two planes through sigma2 at 45 degrees to sigma1 and
    sigma3 that contain the P axis (sigma1). ``None`` for an isotropic stress, which
    has no preferred orientation."""
    e1, e3 = stress.E1, stress.E3
    if abs(e1 - e3) <= 1e-12 * max(1.0, abs(e1), abs(e3)):
        return None
    p, t = np.asarray(stress.sigma1dir), np.asarray(stress.sigma3dir)
    return _quadrant_arcs((p + t) / np.sqrt(2), (p - t) / np.sqrt(2), p)


class StereoNet:
    """
    Plot features on stereographic projection

    Keyword Args:
        title (str): figure title. Default None.
        title_kws (dict): dictionary of keyword arguments passed to matplotlib suptitle
            method.
        figsize (tuple): Size of the figure without legend and title, in inches.
            The figure grows to fit them. Default (5, 5)
        kind (str): Equal area ("equal-area", "schmidt" or "earea") or equal angle
            ("equal-angle", "wulff" or "eangle") projection. Default is "equal-area"
        hemisphere (str): "lower" or "upper". Default is "lower"
        rotation (Rotation3 or array-like): Rotation applied to the whole net.
            Default None (identity, no rotation)
        rotate_data (bool): Whether plotted data should follow `rotation` along
            with the grid. Default True
        grid (bool): Whether to show the grid. Default is True
        grid_step (float): Grid step. Default 15
        grid_color (color): Grid line color. Default "grey"
        grid_style (str): Grid line style. Default ":"
        clip_pole (float): Clipped cone around poles. Default 15
        primitive_lw (float): Line width of the primitive (outer) circle. Default 1.5
        primitive_color (color): Color of the primitive circle. Default None
            (matplotlib's own default)
        azimuth_ticks (bool): Whether to show N/E/S/W compass tick labels around
            the rim. Default False
        azimuth_ticks_kws (dict): Extra keyword arguments passed to the underlying
            ``set_azimuth_ticks``. Default {}
        legend_position (str): Side of the net where the legend is placed, "right",
            "left", "top" or "bottom". The number of legend columns is chosen so
            the legend is not longer than the net. Default "right"
        legend_kws (dict): Extra keyword arguments passed to matplotlib's
            ``legend``, overriding apsg's defaults. With ``loc`` or
            ``bbox_to_anchor`` the legend is placed as given instead. Default {}

    Note:
        Each `contour()` call owns its own `StereoGrid` -- pass a `Vector3Set`
        to have one created and its density calculated automatically (sized
        per `apsg_conf.stereogrid`'s `type`/`n`), or pass an already-populated
        `StereoGrid` (e.g. built via `apply_func`/`angmech`) to plot it
        directly. Multiple `contour()` calls add independent layers.

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 40))
        >>> s = StereoNet(title="Random linear features")
        >>> s.contour(l)
        >>> s.point(l)
        >>> s.show()
    """

    def __init__(self, **kwargs):
        self._kwargs = apsg_conf.stereonet.copy()
        apsg_conf.stereonet.override(self._kwargs, kwargs)
        self._kwargs["title"] = kwargs.get("title", None)
        check_legend_position(self._kwargs["legend_position"])
        self._projection = _kind_to_projection(self._kwargs["kind"])
        rotation = self._kwargs["rotation"]
        self._rotation = np.eye(3) if rotation is None else np.asarray(rotation)
        self.clear()

    def clear(self):
        """Clear plot"""

        self._artists = []

    # -- rotation ---------------------------------------------------------

    @property
    def rotation(self):
        """The current 3x3 rotation matrix applied to the whole net (grid
        and, when ``rotate_data`` is True, plotted data). Set via the
        ``rotation`` constructor keyword or ``set_rotation``."""
        return self._rotation.copy()

    def set_rotation(self, matrix):
        """Set an arbitrary rotation matrix for the whole net. Accepts
        anything ``np.asarray``-coercible to a 3x3 proper rotation matrix,
        including apsg's own ``Rotation3``; use ``rotation_from_axis_angle``
        (re-exported from this module) to build one from an axis/angle.
        Pass ``None`` to reset to the identity (no rotation).

        Returns:
            None
        """
        self._rotation = np.eye(3) if matrix is None else np.asarray(matrix)
        if hasattr(self, "ax"):
            self.ax.set_rotation(self._rotation)

    def _draw_layout(self):
        if self._kwargs["grid"]:
            self.ax.grid(
                True,
                linestyle=self._kwargs["grid_style"],
                color=self._kwargs["grid_color"],
            )
        else:
            # matplotlib's grid() enables the grid regardless of a false first
            # argument -- with a warning -- when style kwargs are also given, so
            # those must be omitted entirely to actually keep the grid off
            self.ax.grid(False)
        self.ax.set_longitude_grid(self._kwargs["grid_step"])
        self.ax.set_latitude_grid(self._kwargs["grid_step"])
        self.ax.set_clip_pole(self._kwargs["clip_pole"])
        self.ax.spines["geo"].set_linewidth(self._kwargs["primitive_lw"])
        if self._kwargs["primitive_color"] is not None:
            self.ax.spines["geo"].set_edgecolor(self._kwargs["primitive_color"])
        # the axes' own clear() already draws default N/E/S/W compass ticks
        # unconditionally; honor azimuth_ticks=False by removing them, or
        # apply azimuth_ticks_kws (angles/labels/frac/tick_frac/...) on top
        if self._kwargs["azimuth_ticks"]:
            azimuth_ticks_kws = dict(self._kwargs["azimuth_ticks_kws"])
            angles = azimuth_ticks_kws.pop("angles", [0, 90, 180, 270])
            labels = azimuth_ticks_kws.pop("labels", ["N", "E", "S", "W"])
            self.ax.set_azimuth_ticks(angles, labels, **azimuth_ticks_kws)
        else:
            self.ax._clear_azimuth_ticks()
        # keep the graticule strictly behind every plotted artist (points,
        # great circles, filled contours, ...) -- matplotlib's own default
        # otherwise draws gridlines above patch-like artists such as a
        # filled contour, letting the grid show through it
        self.ax.set_axisbelow(True)
        self.ax.patch.set_zorder(0)
        self.primitive = self.ax.patch

    def _plot_artists(self):
        for artist in self._artists:
            if artist.args and all(
                isinstance(arg, FeatureSet) and len(arg) == 0 for arg in artist.args
            ):
                continue  # empty sets, nothing to draw
            plot_method = getattr(self, artist.stereonet_method)
            plot_method(*artist.args, **artist.kwargs)

    def to_json(self):
        """Return stereonet as JSON dict."""

        artists = [artist.to_json() for artist in self._artists]
        return {"kwargs": self._kwargs, "artists": artists}

    @classmethod
    def from_json(cls, json_dict):
        """Create stereonet from JSON dict."""

        s = cls(**json_dict["kwargs"])
        s._artists = [
            stereonetartist_from_json(artist) for artist in json_dict["artists"]
        ]
        return s

    def save(self, filename):
        """
        Save stereonet to pickle file

        Args:
            filename (str): name of picke file
        Returns:
            None: The stereonet is serialized and written to a pickle file.
        """
        with open(filename, "wb") as f:
            pickle.dump(self.to_json(), f, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename):
        """
        Load stereonet from pickle file

        Args:
            filename (str): name of picke file
        Returns:
            StereoNet: Loaded stereonet instance from pickle file.
        """
        with open(filename, "rb") as f:
            data = pickle.load(f)
        return cls.from_json(data)

    def init_figure(self):
        """Create the figure of the plot."""
        self.fig = plt.figure(
            figsize=self._kwargs["figsize"],
            dpi=apsg_conf.dpi,
            facecolor=apsg_conf.facecolor,
            layout="constrained",
        )
        netname = "Schmidt net" if self._projection == "schmidt" else "Wulff net"
        if hasattr(self.fig.canvas.manager, "set_window_title"):
            self.fig.canvas.manager.set_window_title(netname)

    def _render(self, owned=False):
        self.ax = self.fig.add_subplot(
            projection=self._projection,
            hemisphere=self._kwargs["hemisphere"],
            rotation=self._rotation,
            rotate_data=self._kwargs["rotate_data"],
        )
        self._draw_layout()
        # legend entries of scatter sizes/colors and the colorbar inset, filled
        # by _scatter and _contour
        self._extra_legend = ([], [])
        self._colorbar = None
        self._plot_artists()
        h, labels = self.ax.get_legend_handles_labels()
        self._layout = FigureLayout(
            self.fig,
            self.ax,
            h + self._extra_legend[0],
            labels + self._extra_legend[1],
            position=self._kwargs["legend_position"],
            legend_kws=self._kwargs["legend_kws"],
            title=self._kwargs["title"],
            title_kws=self._kwargs["title_kws"],
        )
        self._layout.apply(owned=owned)

    def render2fig(self, fig):
        """
        Plot stereonet to already existing figure or subfigure

        The figure size is kept. Use a figure with constrained layout, so the
        legend and title fit next to the net.

        Args:
            fig (Figure): A mtplotlib Figure artist
        Returns:
            None: The stereonet is rendered on the provided figure.
        """
        self.fig = fig
        self._render()

    def format_coord(self, x, y):
        """Format stereonet coordinates.

        Uses the same axial hemisphere convention as ``point()``/
        ``great_circle()``/``contour()`` (a 180 degree rotation for
        ``hemisphere="upper"``, via ``_hemisphere_rotate``), not the
        directional one ``vector()`` needs -- the latter is a reflection
        that flips which raw vectors land inside the primitive circle at
        all, which previously made this cursor readout blank across the
        whole net whenever ``hemisphere="upper"``. ``_data_to_axial``
        inverts ``_fold_axial_to_data`` (hemisphere and, when
        ``rotate_data`` is True, the net's own rotation) to recover the
        true feature under the cursor; ``project(..., fold=True)`` then
        re-applies that same forward transform to check membership in the
        primitive circle exactly as ``point()`` would place this vector.
        """

        if x is not None and y is not None:
            v = self.ax._data_to_axial(x, y)[0]
            X, Y = self.ax.project(v, clip_inside=False, fold=True)
            if (X - 0.5) ** 2 + (Y - 0.5) ** 2 <= 0.25:
                lcoord = Lineation(*v)
                fcoord = Foliation(*v)
                return f"{lcoord} {fcoord}"
        return ""

    def show(self):
        """Show stereonet."""

        if hasattr(self, "fig"):
            plt.close(self.fig)  # close previously rendered figure
        self.init_figure()
        try:
            self._render(owned=True)
        except Exception:
            plt.close(self.fig)  # don't leak the figure of a failed render
            raise
        self._layout.connect_resize()
        self.ax.format_coord = self.format_coord  # ty: ignore
        plt.show()

    def savefig(self, filename="stereonet.png", **kwargs):
        """
        Save stereonet figure to graphics file

        Keyword Args:
            filename (str): filename

        All others kwargs are passed to matplotlib `Figure.savefig`
        Returns:
            None: The figure is saved to the specified graphics file.
        """
        if hasattr(self, "fig"):
            plt.close(self.fig)  # close previously rendered figure
        self.init_figure()
        try:
            self._render(owned=True)
        except Exception:
            plt.close(self.fig)  # don't leak the figure of a failed render
            raise
        self.fig.savefig(filename, **kwargs)
        plt.close(self.fig)  # don't leave open for Jupyter's auto-display

    ########################################
    # STYLED PLOTTING                      #
    ########################################

    def plot(self, style, *args):
        """
        Plot features using apsg styles.

        Args:
            style: apsg plotting style. See stereonet_styles
            *args: any number of features to be plotted

        Note:
            Features in args are automatically filtered by style to accept only compatible features

        Returns:
            None: Features are plotted using the provided style.
        """
        if not isinstance(style, StereoNetStyle):
            raise TypeError("Style must be StereoNetStyle object")

        try:
            artist = style.create_artist(*args)
        except TypeError as err:
            warnings.warn(str(err), stacklevel=2)
            return
        if len(artist.args) > 0:
            self._artists.append(artist)

    def _add_artist(self, factory_method, *args, **kwargs):
        try:
            self._artists.append(factory_method(*args, **kwargs))
        except TypeError as err:
            warnings.warn(str(err), stacklevel=3)

    ########################################
    # PLOTTING METHODS                     #
    ########################################

    def point(self, *args, **kwargs):
        """
        Plot linear feature(s) or poles of planar features as point(s).

        Args:
            *args: Vector3 or Vector3Set like feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            mec (color): Set the edge color. Default None
            mfc (color): Set the face color. Default None
            mew (float): Set the marker edge width. Default 1
            ms (float): Set the marker size. Default 6
            marker (str): Marker style string. Default "o"
            ls (str): Line style string (only for multiple features).
                Default None

        Returns:
            None: Linear features or poles are plotted as points.
        """
        self._add_artist(StereoNetArtistFactory.create_point, *args, **kwargs)

    # backward compatibility
    line = pole = point

    def vector(self, *args, **kwargs):
        """
        Plot vector feature(s) as point(s).

        Note: Markers are filled on lower and open on upper hemisphere.

        Args:
            *args: Vector3 or Vector3Set like feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            mec (color): Set the edge color. Default None
            mfc (color): Set the face color. Default None
            mew (float): Set the marker edge width. Default 1
            ms (float): Set the marker size. Default 6
            marker (str): Marker style string. Default "o"
            ls (str): Line style string (only for multiple features).
                Default None

        Returns:
            None: Vector features are plotted as points.
        """
        self._add_artist(StereoNetArtistFactory.create_vector, *args, **kwargs)

    def scatter(self, *args, **kwargs):
        """
        Plot vector-like feature(s) as point(s).

        Note: This method is using scatter plot to allow variable colors
            or sizes of points

        Args:
            *args: Vector3 or Vector3Set like feature(s)

        Keyword Args:
            s (list or array): Marker sizes.
            c (list or array): Marker colors.
            alpha (scalar): Set the alpha value. Default None
            linewidths (float): The linewidth of the marker edges. Default 1.5
            marker (str): Marker style string. Default "o"
            cmap (str): Mtplotlib colormap. Default None
            legend (bool): Whether to show legend. Default False
            num (int): NUmber of legend items. Default "auto"

        Returns:
            None: Vector-like features are plotted as points with variable properties.
        """
        self._add_artist(StereoNetArtistFactory.create_scatter, *args, **kwargs)

    def great_circle(self, *args, **kwargs):
        """
        Plot planar feature(s) as great circle(s).

        Note: ``great_circle`` has also alias ``gc``

        Args:
            *args: Foliation or FoliationSet feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5

        Returns:
            None: Planar features are plotted as great circles.
        """
        self._add_artist(StereoNetArtistFactory.create_great_circle, *args, **kwargs)

    gc = great_circle

    def arc(self, *args, **kwargs):
        """
        Plot arc(s) between vectors.

        Two calling conventions are supported:

        - Pass one or more ``Arc``/``ArcSet`` instances -- each contributes its own
          independently-configured curved path (see ``Arc`` for how ``curvature``,
          ``positive`` and ``short`` control its shape).
        - Pass several raw ``Vector3`` (or ``Vector3Set``) like features in connection
          order -- consecutive pairs are connected by a plain great-circle arc
          (equivalent to ``Arc(p1, p2)`` with default ``curvature=0, positive=True,
          short=True``). This is the legacy convention and remains fully supported.

        An arc is drawn as a path on the sphere, exactly as computed, and only where it
        runs through the displayed hemisphere. E.g. ``short=False`` between two
        lineations shows just the two pieces beyond the endpoints, leaving a gap where
        the short arc would be; the piece through the other hemisphere is visible on a
        net with ``hemisphere="upper"``.

        Args:
            *args: Arc or ArcSet instance(s), or Vector3/Vector3Set like feature(s) to
                connect pairwise in sequence.

        Keyword Args:
            kind (str): Rendering mode, "line", "points" or "filled". Default "line".
                "filled" fills the polygon bounded by the arcs taken in order, closed
                by great-circle arcs between the last and the first point, using only
                ``alpha`` and ``color`` (no outline)
            region (str): Which side of the polygon "filled" fills, "inside" or
                "outside". "inside" is the side not containing the point antipodal to
                the net's center; "outside" is the rest of the net. Default "inside"
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color. Default None
            ls (str): Line style string (line mode). Default "-"
            lw (float): Set line width (line mode). Default 1.5
            marker (str): Marker style (points mode). Default "o"
            ms (int): Marker size (points mode). Default 6
            mec (color): Marker edge color (points mode). Default None
            mfc (color): Marker face color (points mode). Default None
            mew (int): Marker edge width (points mode). Default 1

        Returns:
            None: Arc(s) are plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_arc, *args, **kwargs)

    def cone(self, *args, **kwargs):
        """
        Plot cone(s) as small circle(s) with given apical angle(s).

        Args:
            *args: Cone or ConeSet feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5

        Returns:
            None: Cones are plotted as small circles with given apical angles.
        """
        self._add_artist(StereoNetArtistFactory.create_cone, *args, **kwargs)

    def pair(self, *args, **kwargs):
        """
        Plot pair feature(s) as great circle and point.

        Args:
            *args: Pair or PairSet feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5
            line_marker (str): Marker style string for point. Default "o"

        Returns:
            None: Pair features are plotted as great circle and point.
        """
        self._add_artist(StereoNetArtistFactory.create_pair, *args, **kwargs)

    def fault(self, *args, **kwargs):
        """
        Plot fault feature(s) as great circle and arrow.

        Note: Arrow is styled according to default arrow config

        Args:
            *args: Fault or FaultSet feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5

        Returns:
            None: Fault features are plotted as great circle and arrow.
        """
        self._add_artist(StereoNetArtistFactory.create_fault, *args, **kwargs)

    def hoeppner(self, *args, **kwargs):
        """
        Plot fault or pair feature(s) on Hoeppner (tangent lineation) plot.

        Note: Arrow is styled according to default arrow config, except its
            pivot, which is taken from apsg_conf.stereonet_hoeppner.pivot
            (default "middle"). A ``Pair``/``PairSet`` has no movement sense,
            so its lineation is drawn as a plain line through the plane's
            pole, with no arrowhead, instead of an arrow.

        Args:
            *args: Fault, FaultSet, Pair or PairSet feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color of the point. Default None
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5

        Returns:
            None: Fault/pair features are plotted on Hoeppner plot.
        """
        self._add_artist(StereoNetArtistFactory.create_hoeppner, *args, **kwargs)

    def dihedra(self, *args, **kwargs):
        """
        Plot the extensional dihedra of fault feature(s).

        Each fault is drawn as a filled polygon, the two opposite quadrants between the
        fault plane and the auxiliary plane (perpendicular to the slip) that contain
        the T axis. Overlapping polygons of a ``FaultSet`` add up.

        Args:
            *args: Fault or FaultSet feature(s)

        Keyword Args:
            color (color): Set the fill color. Default None
            alpha (scalar): Set the alpha value. Default None, i.e. 0.3 for a few
                faults, lowered as 1.5 / n for larger sets
            label (str): Legend label. Default depends on the features

        Returns:
            None: Fault dihedra are plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_dihedra, *args, **kwargs)

    def beachball(self, *args, **kwargs):
        """
        Plot beach ball of stress tensor(s).

        The two nodal planes pass through the intermediate principal stress at 45
        degrees to the maximum (sigma1, the P axis) and minimum (sigma3, the T axis)
        principal stresses and divide the net into four quadrants. The quadrants
        containing the P axis, i.e. the compressive ones, are filled. Beach balls of a
        ``Stress3Set`` add up where they overlap. Isotropic stress has no
        orientation and is not drawn.

        Args:
            *args: Stress3 or Stress3Set feature(s)

        Keyword Args:
            color (color): Set the fill color. Default "k"
            alpha (scalar): Set the alpha value. Default None, i.e. 1 for a single
                stress, lowered as 1.5 / n for larger sets
            label (str): Legend label. Default depends on the features

        Returns:
            None: Beach balls are plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_beachball, *args, **kwargs)

    def arrow(self, *args, **kwargs):
        """
        Plot arrow at position of first argument
        and oriented in direction of second.

        Note: You should pass two features

        Args:
            *args: Vector3 or Vector3Set like feature(s)

        Keyword Args:
            color (color): Set the color of the arrow. Default None
            width (int): Width of arrow. Default 2
            headwidth (int): Width of arrow head. Default 5
            pivot (str): Arrow pivot. Default "mid"
            units (str): Arrow size units. Default "dots"

        Returns:
            None: Arrow is plotted at the specified position and direction.
        """
        self._add_artist(StereoNetArtistFactory.create_arrow, *args, **kwargs)

    def tensor(self, *args, **kwargs):
        """
        Plot principal planes or principal directions of tensor.

        Args:
            *args: OrientationTensor3 like feature, or a set of them (e.g. ``EllipsoidSet``)

        Keyword Args:
            planes (bool): When True, plot principal planes, otherwise principal
                directions. Default True
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color. Default is red, green, blue for s1, s2, s3
            ls (str): Line style string (only for multiple features).
                Default "-"
            lw (float): Set line width. Default 1.5
            mec (color): Set the marker edge color (principal directions only).
                Default None (same as color)
            mew (float): Set the marker edge width. Default 1
            ms (float): Set the marker size. Default 9
            marker (str): Marker style string. Default "o"

        Returns:
            None: Principal planes or directions of tensor are plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_tensor, *args, **kwargs)

    def stress(self, *args, **kwargs):
        """
        Plot principal stresses of stress tensor.

        Args:
            *args: Stress3 feature(s)

        Keyword Args:
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color. Default is red, green, blue for s1, s2, s3
            mec (color): Set the marker edge color. Default None (same as color)
            mew (float): Set the marker edge width. Default 1
            ms (float): Set the marker size. Default 12
            marker (str): Marker style string. Default "*"

        Returns:
            None: Principal stresses are plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_stress, *args, **kwargs)

    def confidence(self, *args, **kwargs):
        """
        Plot confidence cone or ellipse around orientation data.

        For ``method`` in ``"fisher"``, ``"watson"`` and ``"bootstrap"`` a circular
        confidence cone (single half-angle) is plotted around the mean direction. For
        ``method="bingham"`` an elliptical confidence region (two independent semi-angles)
        is plotted around a chosen eigenvector of the orientation tensor, using the
        large-sample (central limit theorem) distribution of the eigenvector. For
        girdle data the Watson cone is around the pole of the girdle. See
        ``Vector3Set.fisher_statistics``, ``Vector3Set.watson_statistics`` and
        ``Vector3Set.bingham_statistics`` for the underlying statistics. ``"kent"`` and
        ``"esag"`` plot the confidence ellipse of the mean direction of the fitted
        ``Kent`` or ``ESAG`` distribution (``mean_confidence``); axial data are flipped
        into one hemisphere first, as for ``"fisher"``. The bootstrap
        cone resamples the data with replacement and takes the ``level``-percentile of
        the angular deviation of the resampled principal eigenvectors from the sample's;
        ``"bootstrap_ellipse"`` draws the elliptical region of Constable & Tauxe (1990)
        of the same resamples, see ``Vector3Set.bootstrap_statistics``.

        For pairs (``PairSet`` or ``FaultSet``) ``method="lisle"`` (the default for
        them) plots the confidence ellipses of the mean lineation and the mean foliation
        normal of Lisle (1989), see ``PairSet.lisle_statistics``.

        A ``ConfidenceRegion`` (e.g. of ``Kent.mean_confidence()`` or the ``region``
        of ``bailey_halls_mean``) is drawn as given, a cone or an ellipse
        (``method="region"``, the default for them).

        For groups of symmetric tensors (``EllipsoidSet`` or ``Stress3Set``) use
        ``method="jelinek"`` (the default when only tensor sets are passed): the
        confidence ellipses of the principal axes of the mean tensor are plotted (all
        three, or a single one selected by ``which``), following the linear perturbation
        method of Jelinek (1978). See ``EllipsoidSet.mean_tensor`` and
        ``Stress3Set.mean_tensor``. ``method="bootstrap_tensor"`` (``EllipsoidSet`` only)
        draws the regions containing the bootstrapped axes of the mean tensor
        (Constable and Tauxe, 1990, ``EllipsoidSet.bootstrap_tensor``), which are
        larger than the linearised ones when eigenvalues are close.

        Args:
            *args: Vector3Set like feature(s), e.g. LineationSet or FoliationSet, or
                EllipsoidSet and Stress3Set feature(s) for ``method="jelinek"``. Vector
                sets and tensor sets cannot be combined in one call.

        Keyword Args:
            method (str): "fisher", "bingham", "watson", "bootstrap",
                "bootstrap_ellipse", "kent", "esag", "jelinek", "bootstrap_tensor" or "lisle". Default
                "fisher" for vector sets, "watson" for lineation and foliation sets (``fisher_statistics`` of
                axial data is deprecated), "jelinek" for tensor sets and "lisle"
                for pair and fault sets
            which (int): index (0, 1 or 2) of the eigenvector the ellipse is
                centered on (``method="bingham"``, ``"jelinek"`` and ``"bootstrap_tensor"`` only). 0 is
                the major eigenvector, 2 is the minor (pole) eigenvector. Default None,
                which means 0 for ``"bingham"`` and, for ``"jelinek"``, the ellipses
                of all three principal axes of the mean tensor are plotted.
            level (float): confidence level. Default 0.95
            n_resamples (int): number of bootstrap resamples (``method="bootstrap"``,
                ``"bootstrap_ellipse"`` and ``"bootstrap_tensor"`` only). Default 1000
            normalize (bool): normalize tensors by their mean value before averaging
                (``method="jelinek"`` only). Default False
            anisoft (bool): multiply the tilts of the principal axes by an extra
                factor ``(n - 1) / n``, as jelinekstat and TomoFab do, giving smaller
                ellipses (``method="jelinek"`` only). Default False
            alpha (scalar): Set the alpha value. Default None
            color (color): Set the color. Default None
            ls (str): Line style string. Default "--"
            lw (float): Set line width. Default 1.5

        Returns:
            None: Confidence cone or ellipse is plotted.
        """
        self._add_artist(StereoNetArtistFactory.create_confidence, *args, **kwargs)

    def contour(self, source, **kwargs):
        """
        Plot contours in multiples of uniform distribution.

        Each call owns its own ``StereoGrid``, so multiple ``contour()``
        calls on the same ``StereoNet`` add independent layers.

        Args:
            source: Vector3Set like feature -- a new ``StereoGrid`` is
                created and its density calculated immediately using
                `method`/`sigma`/`n_max` below; or an already-populated
                ``StereoGrid`` (e.g. built via ``apply_func``/``angmech``),
                plotted as-is with `method`/`sigma`/`n_max` ignored.

        Keyword Args:
            method (str): "kamb" for modified Kamb contouring technique with exponential
                smoothing or "sph" for spherical harmonics method. Default "kamb"
            levels (int or list): number or values of contours. Default 6
            cmap: matplotlib colormap. Default "Greys" when `clip` is True, or
                "RdBu_r" (diverging, centered on 0) when `clip` is False
            clip (bool): restrict to the positive (above-uniform) region only.
                Default True
            colorbar (bool): Show colorbar, in the bottom right corner of the net
                (only one per stereonet). Default False
            colorbar_kws (dict): Extra keyword arguments passed to
                ``Figure.colorbar``. Default {}
            colorbar_bounds (tuple): Position of the colorbar as (x0, y0, width,
                height) in fractions of the net box, shifted right and down by the
                margin of the azimuth tick labels. Default (0.955, 0.02, 0.03, 0.17)
            colorbar_fontsize (float): Font size of colorbar tick labels. Default 7
            alpha (float): transparency. Default None
            antialiased (bool): Default True
            n_max (int): maximum harmonic degree i.e. the angular resolution. Must be
                even number (for "sph" method). Default is derived from `sigma`.
            sigma (float): controls how much to smooth, for either method. Default 3
            filled (bool): filled contours if True, contour lines if False.
                Default True
            linewidth (float): contour lines width (aliased as `lw`). Default 1
            linestyles (str): contour lines style
            line_color (color): color of the black contour-line overlay drawn on
                top of filled contours. Default "k"
        Returns:
            None: Contours in multiples of uniform distribution are plotted.
        """
        if "lw" in kwargs and "linewidth" not in kwargs:
            kwargs["linewidth"] = kwargs.pop("lw")
        artist = StereoNetArtistFactory.create_contour(source, **kwargs)
        self._artists.append(artist)

    def density(self, dist, **kwargs):
        """
        Plot contours of the density of an orientation distribution.

        The density is shown in multiples of uniform distribution, for the axis
        (a direction and its antipode combined), see
        ``StereoGrid.apply_distribution``.

        Args:
            dist: 3D orientation distribution, e.g. ``dist_kent.fit(l)``.

        Keyword Args:
            **kwargs: Same as ``contour`` (``levels``, ``cmap``, ``filled``, ...), except
                the density estimation options. ``label`` defaults to the name of
                the distribution.

        Returns:
            None: Contours of the density are plotted.
        """
        try:
            grid = StereoGrid()
            grid.apply_distribution(dist)
        except TypeError as err:
            warnings.warn(str(err), UserWarning, stacklevel=2)
            return
        kwargs.setdefault("label", type(dist).__name__)
        self.contour(grid, **kwargs)

    ########################################
    # PLOTTING ROUTINES                    #
    ########################################

    def _point(self, *args, **kwargs):
        return [self.ax.point(np.vstack(args), **kwargs)]

    def _vector(self, *args, **kwargs):
        return list(self.ax.vector(np.vstack(args), **kwargs))

    def _great_circle(self, *args, **kwargs):
        return self.ax.great_circle(np.vstack(args), **kwargs)

    def _arc(self, *args, **kwargs):
        kind = kwargs.pop("kind", "line")
        if kind not in ("line", "points", "filled"):
            raise ValueError("kind must be 'line', 'points' or 'filled'")
        region = kwargs.pop("region", "inside")
        if region not in ("inside", "outside"):
            raise ValueError("region must be 'inside' or 'outside'")
        if kind == "filled":
            return self._arc_polygon(args, outside=region == "outside", **kwargs)
        if kind == "points":
            kwargs["ls"] = "none"
            kwargs.setdefault("marker", "o")
        else:
            kwargs["marker"] = "None"

        segments = []
        for a in args:
            curve = np.array([np.asarray(v) for v in a.path()])
            segments.append(curve)
            segments.append(np.full((1, 3), np.nan))
        combined = np.vstack(segments)
        # An arc is a path on the sphere, not an axial feature: never add its
        # antipodal reflection, which would refill the gap left by a short=False arc.
        return [self.ax.path(combined, antipodal=False, **kwargs)]

    def _arc_polygon(self, arcs, outside=False, **kwargs):
        """Fill the polygon bounded by ``arcs`` taken in order, without outline.

        Gaps between consecutive arcs, and between the last and the first one, are
        closed by plain great-circle arcs. With ``outside`` the rest of the net is
        filled instead.
        """
        ring = []
        end = None
        for a in arcs:
            if end is not None and end.angle(a.p1) > 1e-6:
                ring.extend(Arc(end, a.p1).path())
            ring.extend(a.path())
            end = a.p2
        if end.angle(arcs[0].p1) > 1e-6:
            ring.extend(Arc(end, arcs[0].p1).path())
        if len(ring) < 3:  # zero-length arcs: no polygon, for either region
            return []
        fill_kwargs = {key: kwargs[key] for key in kwargs.keys() & {"alpha", "label"}}
        if kwargs.get("color") is not None:
            fill_kwargs["facecolor"] = kwargs["color"]
        return self.ax.polygon(
            np.array([np.asarray(v) for v in ring]),
            outside=outside,
            edgecolor="none",
            linewidth=0,
            **fill_kwargs,
        )

    def _scatter(self, *args, **kwargs):
        legend = kwargs.pop("legend")
        num = kwargs.pop("num")
        X, Y = self.ax.project(np.vstack(args), clip_inside=True, fold=True)
        if kwargs["s"] is not None:
            kwargs["s"] = np.atleast_1d(kwargs["s"])
        if kwargs["c"] is not None:
            kwargs["c"] = np.atleast_1d(kwargs["c"])
        sc = self.ax.scatter(X, Y, transform=self.ax.transAxes, **kwargs)
        if legend:
            prop = "colors" if kwargs.get("c") is not None else "sizes"
            handles, labels = sc.legend_elements(prop, num=num)
            self._extra_legend[0].extend(handles)
            self._extra_legend[1].extend(labels)
        sc.set_clip_path(self.primitive)

    def _cone(self, *args, **kwargs):
        cones = []
        for arg in args:
            cones.extend([arg] if isinstance(arg, Cone) else list(arg))
        segments = []
        for c in cones:
            angles = np.linspace(0, c.revangle, max(2, abs(int(c.revangle))))
            curve = np.array([np.asarray(c.secant.rotate(c.axis, a)) for a in angles])
            segments.append(curve)
            segments.append(np.full((1, 3), np.nan))
            segments.append(-curve)
            segments.append(np.full((1, 3), np.nan))
        combined = np.vstack(segments)
        return [self.ax.path(combined, antipodal=False, **kwargs)]

    def _confidence(self, *args, **kwargs):
        options = {
            key: kwargs.pop(key)
            for key in (
                "method",
                "which",
                "level",
                "n_resamples",
                "normalize",
                "anisoft",
            )
        }
        gap = np.full((1, 3), np.nan)
        segments = []
        for arg in args:
            # a confidence region is axial: draw it around the antipode too
            pts = confidence_curve(arg, **options)
            segments.extend([pts, gap, -pts, gap])
        return [self.ax.path(np.vstack(segments), antipodal=False, **kwargs)]

    def _pair(self, *args, **kwargs):
        line_marker = kwargs.pop("line_marker")
        h = self._great_circle(*[arg.fol for arg in args], **kwargs)
        self._point(
            *[arg.lin for arg in args],
            marker=line_marker,
            ls="none",
            color=h[0].get_color(),
            mfc=h[0].get_color(),
            mec=h[0].get_color(),
            ms=kwargs.get("ms"),
        )

    def _fault(self, *args, **kwargs):
        h = self._great_circle(*[arg.fol for arg in args], **kwargs)
        quiver_kwargs = apsg_conf.stereonet_arrow.copy()
        quiver_kwargs["pivot"] = "tail"
        quiver_kwargs["color"] = h[0].get_color()
        for arg in args:
            self._arrow(arg.lin, sense=arg.sense, **quiver_kwargs)

    def _hoeppner(self, *args, **kwargs):
        pivot = kwargs.pop("pivot")
        h = self._point(*[arg.fol for arg in args], **kwargs)
        quiver_kwargs = apsg_conf.stereonet_arrow.copy()
        quiver_kwargs["pivot"] = pivot
        quiver_kwargs["color"] = h[0].get_color()
        for arg in args:
            if isinstance(arg, (Fault, FaultSet)):
                self._arrow(arg.fol, arg.lin, sense=arg.sense, **quiver_kwargs)
            else:
                # Pair/PairSet: no movement sense, so no arrowhead -- a plain
                # line through the planar symbol's center (pivot="middle").
                line_kwargs = dict(
                    quiver_kwargs, headwidth=0, headlength=0, headaxislength=0
                )
                self._arrow(arg.fol, arg.lin, sense=1, **line_kwargs)

    def _fill_quadrants(self, quads, max_alpha, **kwargs):
        """Fill each ``(arcset, outside)`` of ``quads`` with one color and one legend
        entry, shared by ``dihedra`` and ``beachball``."""
        if not quads:
            return []
        color = kwargs.pop("color", None)
        if color is None:
            color = self.ax._get_lines.get_next_color()
        label = kwargs.pop("label", None)
        if kwargs.get("alpha") is None:  # keep overlaps of a large set readable
            kwargs["alpha"] = min(max_alpha, 1.5 / len(quads))
        handles = []
        for arcs, outside in quads:
            legend = {"label": label} if label is not None and not handles else {}
            handles.extend(
                self._arc_polygon(
                    tuple(arcs), outside=outside, color=color, **legend, **kwargs
                )
            )
        return handles

    def _dihedra(self, *args, **kwargs):
        faults = []
        for arg in args:
            faults.extend([arg] if isinstance(arg, Fault) else list(arg))
        return self._fill_quadrants([_dihedra_arcs(f) for f in faults], 0.3, **kwargs)

    def _beachball(self, *args, **kwargs):
        stresses = []
        for arg in args:
            stresses.extend([arg] if isinstance(arg, Stress3) else list(arg))
        quads = [q for q in map(_beachball_arcs, stresses) if q is not None]
        return self._fill_quadrants(quads, 1.0, **kwargs)

    def _arrow(self, *args, **kwargs):
        sense = kwargs.pop("sense") * np.ones(
            np.atleast_2d(np.asarray(args[0])).shape[0]
        )
        x, y = self.ax.project(np.asarray(args[0]), clip_inside=True, fold=True)
        inside = ~np.isnan(x)
        x, y, sense = x[inside], y[inside], sense[inside]
        if len(args) > 1:
            dx, dy = self.ax.project(np.asarray(args[1]), clip_inside=True, fold=True)
            dx, dy = dx[~np.isnan(dx)], dy[~np.isnan(dy)]
        else:
            dx, dy = x, y
        # dx, dy are axes-fraction coordinates, so they must be re-centered
        # on the net's true-vertical reference point (the disk center
        # (0.5, 0.5) only when the net is unrotated -- see
        # ``vertical_axes_fraction``) before use as a direction.
        cx, cy = self.ax.vertical_axes_fraction()
        dx, dy = dx - cx, dy - cy
        mag = np.hypot(dx, dy)
        u, v = sense * dx / mag, sense * dy / mag
        h = self.ax.quiver(x, y, u, v, transform=self.ax.transAxes, **kwargs)
        h.set_clip_path(self.primitive)

    def _tensor(self, *args, **kwargs):
        # a set is drawn as one feature set per principal axis, so each axis gets
        # a single legend entry
        if isinstance(args[0], Tensor3):
            fols = args[0].eigenfols()
            lins = args[0].eigenlins()
        else:
            fols = [FoliationSet([t.eigenfols()[k] for t in args[0]]) for k in range(3)]
            lins = [LineationSet([t.eigenlins()[k] for t in args[0]]) for k in range(3)]
        if kwargs.get("planes"):
            selkw = {
                key: kwargs[key]
                for key in kwargs.keys() & {"alpha", "ls", "lw", "label"}
            }
            if kwargs["color"] is None:
                del kwargs["color"]
            self._great_circle(fols[0], color=kwargs.get("color", "red"), **selkw)
            self._great_circle(fols[1], color=kwargs.get("color", "green"), **selkw)
            self._great_circle(fols[2], color=kwargs.get("color", "blue"), **selkw)
        else:
            selkw = {
                key: kwargs[key]
                for key in kwargs.keys()
                & {"alpha", "marker", "mec", "mew", "ms", "label"}
            }
            kwargs["ls"] = "none"
            if kwargs["color"] is None:
                del kwargs["color"]
            if selkw["label"] != "_tensor":
                selkw["label"] = "S1"
                self._point(lins[0], color=kwargs.get("color", "red"), **selkw)
                selkw["label"] = "S2"
                self._point(lins[1], color=kwargs.get("color", "green"), **selkw)
                selkw["label"] = "S3"
                self._point(lins[2], color=kwargs.get("color", "blue"), **selkw)
            else:
                self._point(lins[0], color=kwargs.get("color", "red"), **selkw)
                self._point(lins[1], color=kwargs.get("color", "green"), **selkw)
                self._point(lins[2], color=kwargs.get("color", "blue"), **selkw)

    def _stress(self, *args, **kwargs):
        selkw = {
            key: kwargs[key]
            for key in kwargs.keys() & {"alpha", "marker", "mec", "mew", "ms", "label"}
        }
        lins = args[0].eigenlins()
        if kwargs["color"] is None:
            del kwargs["color"]
        if selkw["label"] != "_stress":
            selkw["label"] = "σ1"
            self._point(lins[0], color=kwargs.get("color", "red"), **selkw)
            selkw["label"] = "σ2"
            self._point(lins[1], color=kwargs.get("color", "green"), **selkw)
            selkw["label"] = "σ3"
            self._point(lins[2], color=kwargs.get("color", "blue"), **selkw)
        else:
            self._point(lins[0], color=kwargs.get("color", "red"), **selkw)
            self._point(lins[1], color=kwargs.get("color", "green"), **selkw)
            self._point(lins[2], color=kwargs.get("color", "blue"), **selkw)

    def _contour(self, grid, **kwargs):
        colorbar = kwargs.pop("colorbar")
        colorbar_kws = kwargs.pop("colorbar_kws")
        colorbar_bounds = kwargs.pop("colorbar_bounds")
        colorbar_fontsize = kwargs.pop("colorbar_fontsize")
        line_color = kwargs.pop("line_color")
        _ = kwargs.pop("label")
        filled = kwargs.pop("filled")
        linewidth = kwargs.pop("linewidth")
        linestyles = kwargs.pop("linestyles")
        # apsg_conf.stereonet_contour.clip defaults to True; when cmap isn't
        # given explicitly, apsg's own default is "Greys" for that clipped
        # (positive/above-uniform only) view, or "RdBu_r" (diverging, centered
        # on 0, blue below/red above uniform) for the full range when
        # clip=False is requested.
        if kwargs.get("cmap") is None:
            kwargs["cmap"] = "Greys" if kwargs.get("clip") else "RdBu_r"
        if not filled:
            # linewidths/linestyles are meaningless for filled contours
            # (contourf ignores/warns about them) -- only forward for lines
            kwargs["linewidths"] = linewidth
            kwargs["linestyles"] = linestyles
        cf = self.ax.contour(grid=grid._engine, filled=filled, **kwargs)
        if filled:
            # also draw a black contour-line overlay on top of the fill,
            # reusing the fill's own resolved levels so the lines land
            # exactly on the fill boundaries
            line_kwargs = dict(kwargs)
            line_kwargs.pop("norm", None)
            line_kwargs.pop("clip", None)
            line_kwargs["cmap"] = None
            line_kwargs["levels"] = cf.levels
            line_kwargs["colors"] = line_color
            line_kwargs["linewidths"] = linewidth
            line_kwargs["linestyles"] = linestyles
            self.ax.contour(
                grid=grid._engine,
                filled=False,
                _resample_cache=cf._resample_cache,
                **line_kwargs,
            )
        if colorbar:
            self._add_colorbar(cf, colorbar_bounds, colorbar_fontsize, colorbar_kws)

    def _add_colorbar(self, mappable, bounds, fontsize, colorbar_kws):
        # an inset in the bottom right corner of the net, left out of the layout,
        # so it neither moves nor shrinks the net; it is shifted into the margin
        # taken by the E and S azimuth tick labels, away from the primitive circle
        if self._colorbar is not None:
            warnings.warn(
                "Only one contour colorbar can be shown, the next one is skipped.",
                UserWarning,
                stacklevel=2,
            )
            return
        cax = self.ax.inset_axes(bounds)
        cax.set_in_layout(False)
        cax.set_axes_locator(CornerInsetLocator(self.ax, bounds))
        self._colorbar = self.fig.colorbar(
            mappable, cax=cax, **{"ticklocation": "left", **colorbar_kws}
        )
        cax.tick_params(labelsize=fontsize)


def stereonetartist_from_json(obj_json):
    """Rebuild a stereonet artist from its JSON dict."""
    if obj_json["factory"] == "create_contour":
        # a contour artist's args[0] is a StereoGrid's own to_json shape
        # (no "datatype" key), not a feature -- see StereoNetContourArtist.to_json
        grid = StereoGrid.from_json(obj_json["args"][0])
        return StereoNetArtistFactory.create_contour(grid, **obj_json["kwargs"])
    args = tuple([feature_from_json(arg_json) for arg_json in obj_json["args"]])
    return getattr(StereoNetArtistFactory, obj_json["factory"])(
        *args, **obj_json["kwargs"]
    )


# ``quicknet()`` dispatch: (accepted types, ``StereoNet`` method, whether the
# method takes one item per call so a set is plotted item by item). The first
# match wins, so a subclass is listed before its base class (``Fault`` before
# ``Pair``, ``Lineation`` before ``Vector3``, ``Stress3`` before ``Tensor3``).
# ``Foliation``/``FoliationSet`` are handled before, as they depend on
# ``fol_as_pole``.
_QUICKNET_DISPATCH = (
    ((Lineation, LineationSet), "point", False),
    ((Fault, FaultSet), "fault", False),
    ((Pair, PairSet), "pair", False),
    ((Cone, ConeSet), "cone", False),
    ((Arc, ArcSet), "arc", False),
    ((Stress3,), "stress", False),
    ((Stress3Set,), "stress", True),
    ((Tensor3,), "tensor", False),
    # also matches OrientationTensor3Set (an EllipsoidSet subclass)
    ((EllipsoidSet,), "tensor", True),
    ((StereoGrid,), "contour", False),
    ((Vector3, Vector3Set), "vector", False),
)


def _quicknet_plot_one(s, arg, fol_as_pole, **kwargs):
    """Plot a single ``quicknet()`` argument on ``s`` with the ``StereoNet``
    method that has an artist representation for its type (see
    ``_QUICKNET_DISPATCH``), accepting a single feature or its ``*Set``
    counterpart alike."""
    if isinstance(arg, (Foliation, FoliationSet)):
        (s.point if fol_as_pole else s.great_circle)(arg, **kwargs)
        return
    for types, name, per_item in _QUICKNET_DISPATCH:
        if isinstance(arg, types):
            method = getattr(s, name)
            for item in arg if per_item else (arg,):
                method(item, **kwargs)
            return
    warnings.warn(f"{type(arg)} not supported.", stacklevel=3)


def quicknet(*args, **kwargs):
    """
    Function to quickly show or save ``StereoNet`` from args

    Args:
        args: object(s) to be plotted -- any type with a ``StereoNet`` artist
            representation, or its ``*Set`` counterpart: ``Vector3``,
            ``Foliation``, ``Lineation``, ``Pair``, ``Fault``, ``Cone``, ``Arc``,
            ``Ellipsoid``, ``OrientationTensor3``, ``Stress3``, or a ``StereoGrid``.
            A set whose method only accepts one object per call (``Stress3Set``,
            ``EllipsoidSet``/``OrientationTensor3Set``) is plotted one artist
            per item. ``scatter()``, ``confidence()``, ``arrow()`` and
            ``hoeppner()`` need extra arguments/semantics beyond a single
            object and remain reachable only via an explicit ``StereoNet`` call.

    Keyword Args:
        savefig (bool): True to save figure. Default `False`
        filename (str): filename for figure. Default `stereonet.png`
        savefig_kwargs (dict): dict passed to ``plt.savefig``
        fol_as_pole (bool): True to plot planar features as poles,
            False for plotting as great circle. Default `False`
        **kwargs: Additional kwargs are passed to StereoNet method

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 50))
        >>> f = folset.random_fisher(mean=lin(300, 40))
        >>> quicknet(f, l)
    Returns:
        None: Quickly shows or saves a ``StereoNet`` figure from the provided arguments.
    """
    savefig = kwargs.pop("savefig", False)
    filename = kwargs.pop("filename", "stereonet.png")
    savefig_kwargs = kwargs.pop("savefig_kwargs", {})
    fol_as_pole = kwargs.pop("fol_as_pole", False)
    kwargs["label"] = kwargs.get("label", "_nolegend_")
    s = StereoNet(**kwargs)
    for arg in args:
        _quicknet_plot_one(s, arg, fol_as_pole, **kwargs)
    if savefig:
        s.savefig(filename, **savefig_kwargs)
    else:
        s.show()
