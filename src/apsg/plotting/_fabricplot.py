import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from apsg.config import apsg_conf
from apsg.feature import feature_from_json
from apsg.plotting._layout import FigureLayout, check_legend_position
from apsg.plotting._plot_artists import FabricPlotArtistFactory
from apsg.plotting._styles import FabricPlotStyle

__all__ = ["FlinnPlot", "HsuPlot", "RamsayPlot", "VollmerPlot"]


def _flat(values):
    """Join per-argument values (scalars or arrays) into one 1-D array, so that a
    set is drawn with a single artist and a single legend entry."""
    return np.concatenate([np.atleast_1d(v) for v in values])


class FabricPlot:
    """
    Metaclas for Fabric plots
    """

    def __init__(self, **kwargs):
        self._kwargs = apsg_conf.fabricplot.copy()
        apsg_conf.fabricplot.override(self._kwargs, kwargs)
        check_legend_position(self._kwargs["legend_position"])
        self._artists = []

    def _finish_layout(self):
        """Hook to adjust the axes after the artists are plotted, before the
        legend is placed."""

    def clear(self):
        """Clear fabric plot."""

        self._artists = []

    def _plot_artists(self):
        for artist in self._artists:
            plot_method = getattr(self, artist.fabricplot_method)
            plot_method(*artist.args, **artist.kwargs)

    def to_json(self):
        """Return fabric plot as JSON dict."""

        artists = [artist.to_json() for artist in self._artists]
        return {"kwargs": self._kwargs, "artists": artists}

    @classmethod
    def from_json(cls, json_dict):
        """Create fabric plot from JSON dict."""

        s = cls(**json_dict["kwargs"])
        s._artists = [fabricartist_from_json(artist) for artist in json_dict["artists"]]
        return s

    def save(self, filename):
        """
        Save fabric plot to pickle file

        Args:
            filename (str): name of picke file
        Returns:
            None: The fabric plot is serialized and written to a pickle file.
        """
        with open(filename, "wb") as f:
            pickle.dump(self.to_json(), f, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename):
        """
        Load fabric plot from pickle file

        Args:
            filename (str): name of picke file
        Returns:
            FabricPlot: Loaded fabric plot instance from pickle file.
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
        if hasattr(self.fig.canvas.manager, "set_window_title"):
            self.fig.canvas.manager.set_window_title(self.window_title)  # ty: ignore

    def _render(self, owned=False):
        self._draw_layout()  # ty: ignore
        self._plot_artists()
        self._finish_layout()
        h, lbls = self.ax.get_legend_handles_labels()  # ty: ignore
        self._layout = FigureLayout(
            self.fig,
            self.ax,  # ty: ignore
            h,
            lbls,
            position=self._kwargs["legend_position"],
            legend_kws=self._kwargs["legend_kws"],
            title=self._kwargs["title"],
            title_kws=self._kwargs["title_kws"],
        )
        self._layout.apply(owned=owned)

    def render2fig(self, fig):
        """
        Plot stereonet to already existing figure or subfigure

        Args:
            fig (Figure): A mtplotlib Figure artist
        Returns:
            None: The fabric plot is rendered on the provided figure.
        """
        self.fig = fig
        self._render()

    def show(self):
        """Show deformation plot."""

        if hasattr(self, "fig"):
            plt.close(self.fig)  # close previously rendered figure
        self.init_figure()
        try:
            self._render(owned=True)
        except Exception:
            plt.close(self.fig)  # don't leak the figure of a failed render
            raise
        self._layout.connect_resize()
        plt.show()

    def savefig(self, filename="fabricplot.png", **kwargs):
        """
        Save fabric plot figure to graphics file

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
            style: apsg plotting style. See fabricplot_styles
            *args: any number of features to be plotted

        Note:
            Features in args are automatically filtered by style to accept only compatible features

        Returns:
            None: Features are plotted using the provided style.
        """
        if not isinstance(style, FabricPlotStyle):
            raise TypeError("Style must be FabricPlotStyle object")

        artist = style.create_artist(*args)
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
        """Plot Ellipsoid as point."""

        self._add_artist(FabricPlotArtistFactory.create_point, *args, **kwargs)

    def path(self, *args, **kwargs):
        """Plot EllipsoidSet as path."""

        self._add_artist(FabricPlotArtistFactory.create_path, *args, **kwargs)


class VollmerPlot(FabricPlot):
    """
    Represents the triangular fabric plot (Vollmer, 1989).

    Keyword Args:
        title (str): figure title. Default None.
        title_kws (dict): dictionary of keyword arguments passed to matplotlib suptitle
            method.
        ticks (bool): Show ticks. Default True
        n_ticks (int): Number of ticks. Default 10
        tick_size (float): Size of ticks. Default 0.2
        margin (float): Size of margin. Default 0.05
        grid (bool): Show grid. Default is True
        grid_color (str): Matplotlib color of the grid. Default "k"
        grid_style (str): Matplotlib style of the grid. Default ":"
        border_color (color): Color of the triangle/axis border. Default "k"
        border_lw (float): Line width of the triangle/axis border. Default 2
        tick_color (color): Color of the ticks. Default "k"
        tick_lw (float): Line width of the ticks. Default 1
        label_fontsize (int): Font size of corner labels. Default 14
        refline_color (color): Color of the reference diagonal (Ramsay/Flinn).
            Default "k"
        refline_lw (float): Line width of the reference diagonal (Ramsay/Flinn).
            Default 0.5
        background_color (color): Background fill color (Vollmer triangle).
            Default "w"
        figsize (tuple): Size of the figure without legend and title, in inches.
            The figure grows to fit them. Default (5, 5)
        legend_position (str): Side of the plot where the legend is placed, "right",
            "left", "top" or "bottom". The number of legend columns is chosen so
            the legend is not longer than the plot. Default "right"
        legend_kws (dict): Extra keyword arguments passed to matplotlib's
            ``legend``, overriding apsg's defaults. With ``loc`` or
            ``bbox_to_anchor`` the legend is placed as given instead. Default {}

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 40))
        >>> ot = l.ortensor()
        >>> s = VollmerPlot(title="Point distribution")
        >>> s.point(ot)
        >>> s.show()
    """

    def __init__(self, *args, **kwargs):
        self.A = np.array([0, 3**0.5 / 2])
        self.B = np.array([1, 3**0.5 / 2])
        self.C = np.array([0.5, 0])
        self.Ti = np.linalg.inv(np.array([self.A - self.C, self.B - self.C]).T)
        self.window_title = "Vollmer fabric plot"
        super().__init__(**kwargs)

    def _draw_layout(self):
        self.ax = self.fig.add_subplot(111)
        self.ax.format_coord = self.format_coord  # ty: ignore
        self.ax.set_aspect("equal")
        self.ax.set_autoscale_on(False)

        margin = self._kwargs["margin"]
        self.ax.set_axis_off()
        self.ax.set_xlim(self.A[0] - margin, self.B[0] + margin)
        self.ax.set_ylim(self.C[1] - margin, self.A[1] + margin)

        self._draw_triangle()
        self._draw_corner_labels()
        if self._kwargs["grid"]:
            self._draw_triangle_grid()
        if self._kwargs["ticks"]:
            self._draw_triangle_ticks()

    def _draw_triangle(self):
        """Background and border of the projection triangle."""
        background = Polygon(
            [self.A, self.B, self.C],
            color=self._kwargs["background_color"],
            edgecolor=None,
        )
        self.ax.add_patch(background)
        outline = np.c_[self.A, self.B, self.C, self.A]
        self.ax.plot(
            outline[0],
            outline[1],
            color=self._kwargs["border_color"],
            lw=self._kwargs["border_lw"],
        )

    def _draw_corner_labels(self):
        """Label the point, girdle and random corners."""
        fontsize = self._kwargs["label_fontsize"]
        for x, y, label, ha, va in (
            (self.A[0] - 0.02, self.A[1], "P", "right", "bottom"),
            (self.B[0] + 0.02, self.B[1], "G", "left", "bottom"),
            (self.C[0], self.C[1] - 0.02, "R", "center", "top"),
        ):
            self.ax.text(x, y, label, ha=ha, va=va, fontsize=fontsize)

    def _draw_triangle_grid(self):
        """Lines of constant P, G and R every 0.1."""
        style = {
            "color": self._kwargs["grid_color"],
            "ls": self._kwargs["grid_style"],
            "lw": 1,
        }
        for value in np.arange(0.1, 1, 0.1):
            rest = 1 - value
            self._triplot([value, value], [0, rest], [rest, 0], **style)
            self._triplot([0, rest], [value, value], [rest, 0], **style)
            self._triplot([0, rest], [rest, 0], [value, value], **style)

    def _draw_triangle_ticks(self):
        """Tick marks along the three sides."""
        n = self._kwargs["n_ticks"]
        tick_size = self._kwargs["tick_size"]
        r = np.linspace(0, 1, n + 1)
        # (side start, side end, direction in which the ticks point)
        for start, end, direction in (
            (self.A, self.B, self.B - self.C),
            (self.B, self.C, self.C - self.A),
            (self.A, self.C, self.A - self.B),
        ):
            tick = tick_size * direction / n
            x = start[0] * (1 - r) + end[0] * r
            y = start[1] * (1 - r) + end[1] * r
            self.ax.plot(
                np.vstack((x, x + tick[0])),
                np.vstack((y, y + tick[1])),
                color=self._kwargs["tick_color"],
                lw=self._kwargs["tick_lw"],
            )

    def _triplot(self, a, b, c, **kwargs):
        a = np.atleast_1d(a)
        b = np.atleast_1d(b)
        c = np.atleast_1d(c)
        x = (a * self.A[0] + b * self.B[0] + c * self.C[0]) / (a + b + c)
        y = (a * self.A[1] + b * self.B[1] + c * self.C[1]) / (a + b + c)

        self.ax.plot(x, y, **kwargs)

    def _point(self, *args, **kwargs):
        P = _flat([arg.P for arg in args])
        G = _flat([arg.G for arg in args])
        R = _flat([arg.R for arg in args])
        self._triplot(P, G, R, **kwargs)

    def _path(self, *args, **kwargs):
        for arg in args:
            self._triplot(arg.P, arg.G, arg.R, **kwargs)

    def format_coord(self, x, y):
        a, b = self.Ti.dot(np.r_[x, y] - self.C)
        c = 1 - a - b
        if a < 0 or b < 0 or c < 0:
            return ""
        else:
            return f"P:{a:0.2f} G:{b:0.2f} R:{c:0.2f}"


class RamsayPlot(FabricPlot):
    """
    Represents the Ramsay deformation plot.

    Keyword Args:
        title (str): figure title. Default None.
        title_kws (dict): dictionary of keyword arguments passed to matplotlib suptitle
            method.
        ticks (bool): Show ticks. Default True
        n_ticks (int): Number of ticks. Default 10
        tick_size (float): Size of ticks. Default 0.2
        margin (float): Size of margin. Default 0.05
        grid (bool): Show grid. Default is True
        grid_color (str): Matplotlib color of the grid. Default "k"
        grid_style (str): Matplotlib style of the grid. Default ":"
        border_color (color): Color of the triangle/axis border. Default "k"
        border_lw (float): Line width of the triangle/axis border. Default 2
        tick_color (color): Color of the ticks. Default "k"
        tick_lw (float): Line width of the ticks. Default 1
        label_fontsize (int): Font size of corner labels. Default 14
        refline_color (color): Color of the reference diagonal (Ramsay/Flinn).
            Default "k"
        refline_lw (float): Line width of the reference diagonal (Ramsay/Flinn).
            Default 0.5
        background_color (color): Background fill color (Vollmer triangle).
            Default "w"
        figsize (tuple): Size of the figure without legend and title, in inches.
            The figure grows to fit them. Default (5, 5)
        legend_position (str): Side of the plot where the legend is placed, "right",
            "left", "top" or "bottom". The number of legend columns is chosen so
            the legend is not longer than the plot. Default "right"
        legend_kws (dict): Extra keyword arguments passed to matplotlib's
            ``legend``, overriding apsg's defaults. With ``loc`` or
            ``bbox_to_anchor`` the legend is placed as given instead. Default {}

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 40))
        >>> ot = l.ortensor()
        >>> s = RamsayPlot(title="Point distribution")
        >>> s.point(ot)
        >>> s.show()
    """

    def __init__(self, *args, **kwargs):
        self.mx = kwargs.pop("axes_max", "auto")
        super().__init__(**kwargs)
        self.window_title = "Ramsay deformation plot"

    def _draw_layout(self):
        self.ax = self.fig.add_subplot(111)
        self.ax.format_coord = self.format_coord  # ty: ignore
        self.ax.set_aspect("equal")
        self.ax.set_autoscale_on(True)
        self.ax.spines["top"].set_color("none")
        self.ax.spines["right"].set_color("none")
        self.ax.set_xlabel(r"$\varepsilon_2-\varepsilon_3$")
        self.ax.set_ylabel(r"$\varepsilon_1-\varepsilon_2$")
        if self._kwargs["grid"]:
            self.ax.grid(True)

    def _finish_layout(self):
        if self.mx == "auto":
            mx = max(self.ax.get_xlim()[1], self.ax.get_ylim()[1])
        else:
            mx = self.mx
        self.ax.set_xlim(0, mx)
        self.ax.set_ylim(0, mx)
        self.ax.plot(
            [0, mx],
            [0, mx],
            color=self._kwargs["refline_color"],
            lw=self._kwargs["refline_lw"],
        )

    ########################################
    # PLOTTING ROUTINES                    #
    ########################################

    def _point(self, *args, **kwargs):
        e23 = _flat([arg.e23 for arg in args])
        e12 = _flat([arg.e12 for arg in args])

        self.ax.plot(e23, e12, **kwargs)

    def _path(self, *args, **kwargs):
        for arg in args:
            self.ax.plot(arg.e23, arg.e12, **kwargs)

    def format_coord(self, x, y):
        k = y / x if x > 0 else 0
        d = x**2 + y**2
        return f"k:{k:0.2f} d:{d:0.2f}"


class FlinnPlot(FabricPlot):
    """
    Represents the Ramsay deformation plot.

    Keyword Args:
        title (str): figure title. Default None.
        title_kws (dict): dictionary of keyword arguments passed to matplotlib suptitle
            method.
        ticks (bool): Show ticks. Default True
        n_ticks (int): Number of ticks. Default 10
        tick_size (float): Size of ticks. Default 0.2
        margin (float): Size of margin. Default 0.05
        grid (bool): Show grid. Default is True
        grid_color (str): Matplotlib color of the grid. Default "k"
        grid_style (str): Matplotlib style of the grid. Default ":"
        border_color (color): Color of the triangle/axis border. Default "k"
        border_lw (float): Line width of the triangle/axis border. Default 2
        tick_color (color): Color of the ticks. Default "k"
        tick_lw (float): Line width of the ticks. Default 1
        label_fontsize (int): Font size of corner labels. Default 14
        refline_color (color): Color of the reference diagonal (Ramsay/Flinn).
            Default "k"
        refline_lw (float): Line width of the reference diagonal (Ramsay/Flinn).
            Default 0.5
        background_color (color): Background fill color (Vollmer triangle).
            Default "w"
        figsize (tuple): Size of the figure without legend and title, in inches.
            The figure grows to fit them. Default (5, 5)
        legend_position (str): Side of the plot where the legend is placed, "right",
            "left", "top" or "bottom". The number of legend columns is chosen so
            the legend is not longer than the plot. Default "right"
        legend_kws (dict): Extra keyword arguments passed to matplotlib's
            ``legend``, overriding apsg's defaults. With ``loc`` or
            ``bbox_to_anchor`` the legend is placed as given instead. Default {}

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 40))
        >>> ot = l.ortensor()
        >>> s = FlinnPlot(title="Point distribution")
        >>> s.point(ot)
        >>> s.show()
    """

    def __init__(self, *args, **kwargs):
        self.mx = kwargs.pop("axes_max", "auto")
        super().__init__(**kwargs)
        self.window_title = "Flinn deformation plot"

    def _draw_layout(self):
        self.ax = self.fig.add_subplot(111)
        self.ax.format_coord = self.format_coord  # ty: ignore
        self.ax.set_aspect("equal")
        self.ax.set_autoscale_on(True)
        self.ax.spines["top"].set_color("none")
        self.ax.spines["right"].set_color("none")
        self.ax.set_xlabel(r"$R_{YZ}$")
        self.ax.set_ylabel(r"$R_{XY}$")
        if self._kwargs["grid"]:
            self.ax.grid(True)

    def _finish_layout(self):
        if self.mx == "auto":
            mx = max(self.ax.get_xlim()[1], self.ax.get_ylim()[1])
        else:
            mx = self.mx
        self.ax.set_xlim(1, mx)
        self.ax.set_ylim(1, mx)
        self.ax.plot(
            [1, mx],
            [1, mx],
            color=self._kwargs["refline_color"],
            lw=self._kwargs["refline_lw"],
        )

    ########################################
    # PLOTTING ROUTINES                    #
    ########################################

    def _point(self, *args, **kwargs):
        Ryz = _flat([arg.Ryz for arg in args])
        Rxy = _flat([arg.Rxy for arg in args])

        self.ax.plot(Ryz, Rxy, **kwargs)

    def _path(self, *args, **kwargs):
        for arg in args:
            self.ax.plot(arg.Ryz, arg.Rxy, **kwargs)

    def format_coord(self, x, y):
        K = (y - 1) / (x - 1) if x > 1 else 0
        D = np.sqrt((x - 1) ** 2 + (y - 1) ** 2)
        return f"K:{K:0.2f} D:{D:0.2f}"


class HsuPlot(FabricPlot):
    """
    Represents the Hsu fabric plot.

    Keyword Args:
        title (str): figure title. Default None.
        title_kws (dict): dictionary of keyword arguments passed to matplotlib suptitle
            method.
        ticks (bool): Show ticks. Default True
        n_ticks (int): Number of ticks. Default 10
        tick_size (float): Size of ticks. Default 0.2
        margin (float): Size of margin. Default 0.05
        grid (bool): Show grid. Default is True
        grid_color (str): Matplotlib color of the grid. Default "k"
        grid_style (str): Matplotlib style of the grid. Default ":"
        border_color (color): Color of the triangle/axis border. Default "k"
        border_lw (float): Line width of the triangle/axis border. Default 2
        tick_color (color): Color of the ticks. Default "k"
        tick_lw (float): Line width of the ticks. Default 1
        label_fontsize (int): Font size of corner labels. Default 14
        refline_color (color): Color of the reference diagonal (Ramsay/Flinn).
            Default "k"
        refline_lw (float): Line width of the reference diagonal (Ramsay/Flinn).
            Default 0.5
        background_color (color): Background fill color (Vollmer triangle).
            Default "w"
        figsize (tuple): Size of the figure without legend and title, in inches.
            The figure grows to fit them. Default (5, 5)
        legend_position (str): Side of the plot where the legend is placed, "right",
            "left", "top" or "bottom". The number of legend columns is chosen so
            the legend is not longer than the plot. Default "right"
        legend_kws (dict): Extra keyword arguments passed to matplotlib's
            ``legend``, overriding apsg's defaults. With ``loc`` or
            ``bbox_to_anchor`` the legend is placed as given instead. Default {}

    Examples:
        >>> l = linset.random_fisher(mean=lin(120, 40))
        >>> ot = l.ortensor()
        >>> s = HsuPlot(title="Point distribution")
        >>> s.point(ot)
        >>> s.show()
    """

    def __init__(self, *args, **kwargs):
        self.mx = kwargs.pop("axes_max", "auto")
        super().__init__(**kwargs)
        self.window_title = "Hsu deformation plot"

    def _draw_layout(self):
        self.ax = self.fig.add_subplot(111, polar=True)
        self.ax.format_coord = self.format_coord  # ty: ignore
        self.ax.set_theta_zero_location("N")  # ty: ignore
        self.ax.set_theta_direction(-1)  # ty: ignore
        self.ax.set_thetamin(-30)  # ty: ignore
        self.ax.set_thetamax(30)  # ty: ignore
        self.ax.set_xticks([-np.pi / 6, -np.pi / 12, 0, np.pi / 12, np.pi / 6])
        self.ax.set_xticklabels([-1, -0.5, 0, 0.5, 1])  # ty: ignore
        self.ax.set_title(r"$\nu$")
        self.ax.set_ylabel(r"$\bar{\varepsilon}_s$")
        if self._kwargs["grid"]:
            self.ax.grid(True)

    ########################################
    # PLOTTING ROUTINES                    #
    ########################################

    def _point(self, *args, **kwargs):
        lode = _flat([arg.lode for arg in args]) * np.pi / 6
        eoct = _flat([arg.eoct for arg in args])

        self.ax.plot(lode, eoct, **kwargs)

    def _path(self, *args, **kwargs):
        for arg in args:
            self.ax.plot(arg.lode * np.pi / 6, arg.eoct, **kwargs)

    def format_coord(self, x, y):
        return f"lode:{x * 6 / np.pi:0.2f} eoct:{y:0.2f}"


def fabricartist_from_json(obj_json):
    """Rebuild a fabric plot artist from its JSON dict."""
    args = tuple([feature_from_json(arg_json) for arg_json in obj_json["args"]])
    return getattr(FabricPlotArtistFactory, obj_json["factory"])(
        *args, **obj_json["kwargs"]
    )
