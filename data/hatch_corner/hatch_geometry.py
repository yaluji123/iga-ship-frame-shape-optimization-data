"""Geometry and fit constraints for a deck opening with a vertically swept coaming."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import brentq

from fukuda_reference import CROSS_DECK, DECK_BREADTH, OPENING_BREADTH, OPENING_LENGTH

ELL, B, B_HATCH = CROSS_DECK, DECK_BREADTH, OPENING_BREADTH
RIGHT = ELL + OPENING_LENGTH
CORNER = 1261.0
TOP = 600.0
BOTTOM = -TOP
DECK_T, COAM_T = 14.0, 12.0
MAX_SETBACK = 200.0
MIN_RADIUS = 300.0
CARGO_INSET = 450.0
MIN_CARGO_GAP = 10.0
LOCAL_KNOTS = np.linspace(0., 1., 5)
LOCAL_MODE = BSpline.basis_element(LOCAL_KNOTS, extrapolate=False)
LOCAL_SCALE = float(LOCAL_MODE(.5))
LOCAL_LIMIT = .10


def spline_knots(breaks, degree=3):
    bounds = np.asarray(breaks)
    return np.r_[np.repeat(bounds[0], degree), bounds, np.repeat(bounds[-1], degree)]


def cubic_with_acceleration(nodes, acceleration, value=0.0, slope=0.0):
    second = PPoly(np.array([np.diff(acceleration) / np.diff(nodes), acceleration[:-1]]), nodes)
    result = second.antiderivative(2)
    result.c[-1] += value + slope * (result.x[:-1] - result.x[0])
    result.c[-2] += slope
    return result


def blend_segment(start, end, first, slope_first, last, slope_last):
    nodes = np.linspace(start, end, 4)
    a = cubic_with_acceleration(nodes, np.array([0.0, 1.0, 0.0, 0.0]))
    b = cubic_with_acceleration(nodes, np.array([0.0, 0.0, 1.0, 0.0]))
    system = np.array([[a(end), b(end)], [a(end, 1), b(end, 1)]])
    interior = np.linalg.solve(system, [last - first - slope_first * (end - start), slope_last - slope_first])
    return cubic_with_acceleration(nodes, np.r_[0.0, interior, 0.0], first, slope_first)


def build_ordinate_mode():
    left = blend_segment(2300.0, B_HATCH - CORNER, 0.0, 0.0, -CORNER, 1.0)
    right = blend_segment(B_HATCH, 12000.0, 0.0, 1.0, 0.0, 0.0)
    coeff = np.c_[np.zeros(4), left.c, [0.0, 0.0, 1.0, -CORNER], right.c, np.zeros(4)]
    return PPoly(coeff, np.r_[0.0, left.x, right.x, B])


ORDINATE_MODE = build_ordinate_mode()


def build_abscissa_mode():
    tail = ELL + CORNER
    left = blend_segment(900.0, ELL, 0., 0., 0., 1.)
    right = blend_segment(tail, 8000.0, CORNER, 1., 0., 0.)
    coeff = np.c_[np.zeros(4), left.c, [0.,0.,1.,0.], right.c, np.zeros(4)]
    return PPoly(coeff, np.r_[0., left.x, right.x, RIGHT])


ABSCISSA_MODE = build_abscissa_mode()


def arc_coordinates():
    # Taper the second derivative to zero at the two straight joins.
    nodes = np.r_[0.0, 0.025, np.arange(1, 10) / 10, 0.975, 1.0]
    acceleration = np.cos(np.pi * nodes / 2)
    acceleration[[0, -1]] = 0.0
    unit = cubic_with_acceleration(nodes, acceleration)
    unit.c /= unit(1.0)
    return unit


ARC = arc_coordinates()
LEFT_END = -(B_HATCH - CORNER) / (CORNER * float(ARC(1.0, 1)))
RIGHT_END = 1.0 + (RIGHT - ELL - CORNER) / (CORNER * float(ARC(1.0, 1)))
ZETA_DECK = 0.0


def base_curve(q, order=0):
    q = np.asarray(q)
    middle = np.clip(q, 0.0, 1.0)
    early = q < 0.0
    late = q > 1.0
    scale = CORNER
    xp = scale * ARC(middle, order)
    yp = -scale * (-1)**order * ARC(1.0 - middle, order)
    end_speed = scale * ARC(1.0, 1)
    if order == 0:
        xp = np.where(late, scale + end_speed * (q - 1.0), xp) + ELL
        yp = np.where(early, -scale + end_speed * q, yp) + B_HATCH
    if order == 1:
        xp = np.where(late, end_speed, xp)
        yp = np.where(early, end_speed, yp)
    if order >= 2:
        xp = np.where(late | early, 0.0, xp)
        yp = np.where(late | early, 0.0, yp)
    return np.stack([xp, yp], axis=-1)


def local_mode(s, order):
    # The mode and its first two derivatives vanish at both support ends.
    unit = np.clip(s, 0., 1.)
    return np.where((s > 0.) & (s < 1.),LOCAL_MODE(unit,nu=order)/LOCAL_SCALE,0.)


def ordinate_change(y, ratio, order=0, bend=0.):
    identity = y if order == 0 else 1.0 if order == 1 else 0.0
    return (identity + (ratio - 1.0) * ORDINATE_MODE(y, order)
            - bend*CORNER*(-1./CORNER)**order*local_mode((B_HATCH-y)/CORNER,order))


def abscissa_change(x, ratio, order=0, bend=0.):
    identity = x if order == 0 else 1.0 if order == 1 else 0.0
    return (identity + (ratio - 1.0) * ABSCISSA_MODE(x, order)
            + bend*CORNER*(1./CORNER)**order*local_mode((x-ELL)/CORNER,order))


def shape_components(shape):
    values = tuple(shape)
    if len(values)==2:
        return (*values,0.,0.)
    if len(values)!=4:
        raise ValueError("The shape needs two axial ratios and optionally two local coefficients")
    return values


def deck_map(points, shape, order=0):
    rx,ry,hx,hy = shape_components(shape)
    x,y = points
    return abscissa_change(x,rx,order,hx),ordinate_change(y,ry,order,hy)


def curve(q, shape, order=0):
    points = np.moveaxis(base_curve(q),-1,0)
    if order == 0:
        return np.stack(deck_map(points,shape),axis=-1)
    tangent = base_curve(q,1)
    factors = np.stack(deck_map(points,shape,1),axis=-1)
    if order == 1:
        return factors*tangent
    if order != 2:
        raise ValueError(order)
    factor_derivatives = np.stack(deck_map(points,shape,2),axis=-1)
    return factors*base_curve(q,2)+factor_derivatives*tangent**2


def signed_curvature(q, ratio):
    tangent = curve(q, ratio, 1)
    second = curve(q, ratio, 2)
    det = tangent[..., 0] * second[..., 1] - tangent[..., 1] * second[..., 0]
    return det / np.sum(tangent**2, axis=-1)**1.5


@lru_cache
def rounded_spans():
    crossings = [brentq(lambda q: float(ARC(q)-s),0.,1.,xtol=1e-14)
                 for s in LOCAL_KNOTS[1:-1]]
    return np.unique(np.r_[ARC.x,crossings,1.-np.array(crossings)])


def stationary_points(polynomial, a, b):
    return [float(z.real) for z in polynomial.roots()
            if abs(z.imag) < 1e-8 and a < z.real < b]


def curve_extrema(shape):
    """Stationary values of the squared movement and signed curvature span by span."""
    envelope, turns = [], []
    spans = rounded_spans()
    constant = np.array([ELL,B_HATCH])
    for a,b in zip(spans[:-1],spans[1:]):
        fits = [Chebyshev.interpolate(lambda q: curve(q,shape)[:,j]-constant[j],9,domain=[a,b])
                for j in range(2)]
        shift = [p-Chebyshev.interpolate(lambda q: base_curve(q)[:,j]-constant[j],3,domain=[a,b])
                 for j,p in enumerate(fits)]
        squared_shift = shift[0]**2+shift[1]**2
        stations = np.array([a,b,*stationary_points(squared_shift.deriv(),a,b)])
        exact = curve(stations,shape)-base_curve(stations)
        envelope.extend(zip(np.linalg.norm(exact,axis=1),stations))
        x,y = (p.deriv() for p in fits)
        determinant = x*y.deriv()-y*x.deriv()
        speed2 = x*x+y*y
        derivative = 2*determinant.deriv()*speed2-3*determinant*speed2.deriv()
        stations = np.array([a,b,*stationary_points(derivative,a,b)])
        turns.extend(zip(signed_curvature(stations,shape),stations))
    return max(envelope),min(turns),max(turns)


def swept_corner_area(ratio):
    t, w = np.polynomial.legendre.leggauss(10)
    spans = rounded_spans()
    a, b = spans[:-1], spans[1:]
    q = ((a + b)[:, None] + (b - a)[:, None] * t) / 2
    weights = (b - a)[:, None] * w / 2
    return np.sum(weights * (B_HATCH - curve(q, ratio)[..., 1]) * curve(q, ratio, 1)[..., 0])


def deformation_knots():
    return (np.unique(np.r_[ABSCISSA_MODE.x,ELL+CORNER*LOCAL_KNOTS]),
            np.unique(np.r_[ORDINATE_MODE.x,B_HATCH-CORNER*LOCAL_KNOTS]))


def fit_metrics(ratio, seat_shift_limit=MAX_SETBACK):
    rx, ry, _, _ = shape_components(ratio)
    (shift,shift_q),(curvature,q),(largest_curvature,curvature_q) = curve_extrema(ratio)
    x_det,y_det = map(np.min,deck_map((np.linspace(0,RIGHT,20001),np.linspace(0,B,20001)),ratio,1))
    mid = curve(.5,ratio)
    gap = CARGO_INSET - max(mid[0]-ELL,B_HATCH-mid[1]) - COAM_T/2
    return {
        "axis_mm": [CORNER*rx, CORNER*ry],
        "maximum_seating_line_shift_mm": shift,
        "maximum_seating_line_shift_at_q": shift_q,
        "remaining_seating_line_allowance_mm": seat_shift_limit - shift,
        "minimum_mid_surface_radius_mm": 1.0 / abs(curvature),
        "minimum_radius_at_q": float(q),
        "maximum_signed_curvature_per_mm": largest_curvature,
        "maximum_signed_curvature_at_q": curvature_q,
        "open_area_of_symmetry_sector_m2": float((OPENING_LENGTH * B_HATCH - swept_corner_area(ratio)) * 1e-6),
        "minimum_deck_map_jacobian": float(x_det*y_det),
        "conservative_gap_to_cargo_mm": gap,
    }


def coaming_breaks():
    speed = CORNER*float(ARC(1.,1))
    early = LEFT_END + ORDINATE_MODE.x[(ORDINATE_MODE.x > 0.0) & (ORDINATE_MODE.x < B_HATCH - CORNER)] / (
        speed)
    last = ABSCISSA_MODE.x[(ABSCISSA_MODE.x>ELL+CORNER) & (ABSCISSA_MODE.x<RIGHT)]
    late = 1.+(last-ELL-CORNER)/speed
    return np.r_[LEFT_END, early, rounded_spans(), late, RIGHT_END]


def geometry_control_net(ratio):
    """Degree-nine representation of the C2 piecewise-polynomial footprint."""
    breaks = coaming_breaks()
    degree = 9
    t = np.r_[np.repeat(breaks[0],degree+1),np.repeat(breaks[1:-1],degree-2),np.repeat(breaks[-1],degree+1)]
    greville = np.lib.stride_tricks.sliding_window_view(t[1:-1],degree).mean(axis=1)
    # Avoid evaluating just outside the closed interval due to rounding.
    greville[[0, -1]] = breaks[[0, -1]]
    coeff = np.linalg.solve(BSpline.design_matrix(greville, t, degree).toarray(), curve(greville, ratio))
    q = np.linspace(breaks[0], breaks[-1], 4001)
    if np.max(np.abs(BSpline(t, coeff, degree)(q) - curve(q, ratio))) > 1e-8:
        raise ValueError("Coaming footprint did not reproduce as a polynomial spline")
    return t, coeff, degree


def ratio_bounds(seat_shift_limit=MAX_SETBACK):
    limit = seat_shift_limit / CORNER
    return 1.-limit,1.+limit


def refine_breaks(breaks, level):
    breaks = np.unique(np.asarray(breaks))
    if level == 0:
        return breaks
    return np.unique(np.r_[breaks, ((breaks[:-1] + breaks[1:]) / 2)])


@dataclass(frozen=True)
class Cut:
    """Reference locations, independent of the common geometry coefficient."""

    x: np.ndarray
    y: np.ndarray
    w: np.ndarray


def cut_quadrature(xbreaks, ybreaks, order=5):
    points, weights = np.polynomial.legendre.leggauss(order)
    a, b = xbreaks[:-1], xbreaks[1:]
    straight_x, straight_y, wx = [], [], []
    for left, right in zip(a, b):
        if right <= ELL or left >= ELL + CORNER:
            x = left + (right - left) * (points + 1.0) / 2
            straight_x.extend(x)
            straight_y.extend(np.full(len(x), 0.0 if right <= ELL else B_HATCH))
            wx.extend((right - left) * weights / 2)
    x_hit = xbreaks[(xbreaks > ELL) & (xbreaks < ELL + CORNER)]
    y_hit = ybreaks[(ybreaks > B_HATCH - CORNER) & (ybreaks < B_HATCH)]
    crossing = [brentq(lambda q: float(base_curve(q)[i] - val), 0.0, 1.0)
                for i, hits in enumerate((x_hit, y_hit)) for val in hits]
    qbreaks = np.sort(np.r_[rounded_spans(), crossing])
    qbreaks = qbreaks[np.r_[np.diff(qbreaks)>1e-11,True]]
    qmid = (qbreaks[1:] + qbreaks[:-1]) / 2
    qrad = np.diff(qbreaks) / 2
    q = (qmid[:, None] + qrad[:, None] * points).ravel()
    curved = base_curve(q)
    wcurve = (qrad[:, None] * weights).ravel() * base_curve(q, 1)[:, 0]

    x = np.r_[straight_x, curved[:, 0]]
    lower = np.maximum(np.r_[straight_y, curved[:, 1]][:, None], ybreaks[:-1])
    wing = np.maximum(ybreaks[1:] - lower, 0.0)
    along_x, strip = np.nonzero(wing > 0.0)
    y = lower[along_x, strip, None] + wing[along_x, strip, None] * (points + 1.0) / 2
    w = np.r_[wx, wcurve][along_x, None] * wing[along_x, strip, None] * weights / 2
    return Cut(np.repeat(x[along_x], order), y.ravel(), w.ravel())
