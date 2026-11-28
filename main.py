"""DBSCAN playground: every M5+ earthquake of 2025 (USGS data) on a world map.

    python main.py                       interactive: sliders + Run button + click a point
    python main.py --save out.png        no window, just save a picture
"""
import argparse
import colorsys
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.widgets import Button, Slider

from dbscan import dbscan

NOISE = -1
DATA = Path(__file__).parent / "data" / "earthquakes_2025_m5.csv"


def load_quakes(path=DATA):
    """Return an n x 2 array of (longitude, latitude)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [(float(r["longitude"]), float(r["latitude"])) for r in csv.DictReader(f)]
    return np.array(rows)


def color_of(color_id):
    """A distinct colour for every colour id (golden-ratio hues never run out)."""
    return colorsys.hsv_to_rgb((color_id * 0.61803398875) % 1.0, 0.8, 0.85)


class Playground:
    def __init__(self, points, eps, min_pts):
        self.points = points
        self.point_color = np.full(len(points), -1)   # colour id each point had in the last run
        self.next_color = 0
        # distance between every pair of points; only used to mark core points and explain clicks
        diff = points[:, None, :] - points[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(axis=2))

        self.fig, self.ax = plt.subplots(figsize=(13, 8))
        self.fig.subplots_adjust(bottom=0.2, top=0.92)
        self.ax.set_xlim(-180, 180)
        self.ax.set_ylim(-90, 90)
        self.ax.set_aspect("equal")
        self.ax.grid(alpha=0.25)
        self.ax.set_xlabel("longitude")
        self.ax.set_ylabel("latitude")

        # three layers: noise (grey x), border (small dots), core (big dots)
        self.noise_art = self.ax.scatter([], [], marker="x", c="gray", s=14, linewidths=0.8)
        self.border_art = self.ax.scatter([], [], s=14, edgecolors="black", linewidths=0.4)
        self.core_art = self.ax.scatter([], [], s=34, edgecolors="black", linewidths=0.4)
        self.circle = None
        self.info = self.ax.text(0.01, 0.02, "", transform=self.ax.transAxes,
                                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))

        self.eps_slider = Slider(self.fig.add_axes([0.15, 0.09, 0.7, 0.03]),
                                 "eps (circle size, degrees)", 0.5, 10, valinit=eps, valstep=0.1)
        self.min_slider = Slider(self.fig.add_axes([0.15, 0.04, 0.7, 0.03]),
                                 "min_pts (crowd size)", 2, 40, valinit=min_pts, valstep=1)
        # the pure-Python dbscan takes seconds, so it only runs when the button is pressed
        self.run_button = Button(self.fig.add_axes([0.88, 0.04, 0.09, 0.08]), "Run DBSCAN")
        self.run_button.on_clicked(self.run)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.update()

    @property
    def eps(self):
        return self.eps_slider.val

    @property
    def min_pts(self):
        return int(self.min_slider.val)

    def match_colors(self):
        """Give each cluster the colour of the previous cluster it overlaps most.

        So a cluster that survives a new run keeps its colour; a brand-new
        cluster gets a colour nobody has used yet.
        """
        overlaps = []                                  # (shared points, new cluster, old colour)
        for cluster in set(self.labels) - {NOISE}:
            old = self.point_color[(self.labels == cluster) & (self.point_color >= 0)]
            for color, shared in zip(*np.unique(old, return_counts=True)):
                overlaps.append((shared, cluster, color))

        chosen, used = {}, set()
        for shared, cluster, color in sorted(overlaps, reverse=True):
            if cluster not in chosen and color not in used:
                chosen[cluster] = color
                used.add(color)

        new_colors = np.full(len(self.points), -1)
        for cluster in set(self.labels) - {NOISE}:
            if cluster not in chosen:
                chosen[cluster] = self.next_color
                self.next_color += 1
            new_colors[self.labels == cluster] = chosen[cluster]
        self.point_color = new_colors

    def run(self, _=None):
        self.ax.set_title("thinking...")
        self.fig.canvas.draw()
        self.update()

    def update(self):
        self.used_eps, self.used_min = self.eps, self.min_pts   # settings of this run
        self.labels = np.array(dbscan(self.points.tolist(), self.used_eps, self.used_min))
        self.is_core = (self.dist <= self.used_eps).sum(axis=1) >= self.used_min
        self.match_colors()
        noise = self.labels == NOISE
        border = ~noise & ~self.is_core
        core = self.is_core
        for art, mask in ((self.noise_art, noise), (self.border_art, border), (self.core_art, core)):
            art.set_offsets(self.points[mask] if mask.any() else np.empty((0, 2)))
        self.border_art.set_facecolor([color_of(c) for c in self.point_color[border]])
        self.core_art.set_facecolor([color_of(c) for c in self.point_color[core]])

        n_clusters = self.labels.max()   # cluster ids start at 1
        self.ax.set_title(f"{n_clusters} clusters found  |  {core.sum()} core, "
                          f"{border.sum()} border, {noise.sum()} noise (of {len(self.points)} earthquakes)")
        self.show_point(getattr(self, "picked", None))
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        if event.inaxes is not self.ax:
            return
        gap = np.hypot(self.points[:, 0] - event.xdata, self.points[:, 1] - event.ydata)
        self.picked = int(gap.argmin())
        self.show_point(self.picked)
        self.fig.canvas.draw_idle()

    def show_point(self, i):
        """Draw the eps-circle of point i and explain what kind of point it is."""
        if self.circle is not None:
            self.circle.remove()
            self.circle = None
        if i is None:
            self.info.set_text("Click an earthquake to see its circle.")
            return
        x, y = self.points[i]
        self.circle = self.ax.add_patch(Circle((x, y), self.used_eps, fill=False, color="red", lw=1.5))
        count = int((self.dist[i] <= self.used_eps).sum())
        kind = ("CORE: crowded enough, it grows a cluster" if self.is_core[i]
                else "NOISE: alone" if self.labels[i] == NOISE
                else "BORDER: near a core point, but not crowded itself")
        self.info.set_text(f"{count} points in the circle (need {self.used_min})  ->  {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eps", type=float, default=2.0, help="circle radius in degrees")
    parser.add_argument("--min-pts", type=int, default=10, help="points needed in a circle to be a crowd")
    parser.add_argument("--save", metavar="PNG", help="save a picture instead of opening a window")
    args = parser.parse_args()

    if args.save:
        plt.switch_backend("Agg")
    play = Playground(load_quakes(), args.eps, args.min_pts)
    if args.save:
        play.fig.savefig(args.save, dpi=130)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()