"""Projected cubic shell analysis and adjoint search for the coamed hatch sector.

The longitudinal displacement load is symmetric through the deck. Consequently
the deck membrane couples to the even in-plane displacement of the coaming.
The upper half of the coaming carries half the full bulk energy. Its vertical
displacement is odd. The material-edge flux is on the deck only.
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import linalg, sparse
from scipy.interpolate import BSpline
from scipy.optimize import brentq, minimize, nnls
from scipy.sparse.linalg import splu

import hatch_geometry as geometry


E = 206000.0
NU = 0.3
ELASTIC = E / (1 - NU**2) * np.array(
    [[1.0, NU, 0.0], [NU, 1.0, 0.0], [0.0, 0.0, (1 - NU)/2]])
LOAD_DISPLACEMENT = 2.0
RHO = 0.5
SAMPLE_DECK_OFFSET = 90.0
SAMPLE_COAMING_Z = 100.0
PENALTY_FACTOR = 9.0
MIN_FORCE_RATIO = 0.99


def quadrature(boundaries, order=5):
    points, weights = np.polynomial.legendre.leggauss(order)
    left, right = boundaries[:-1], boundaries[1:]
    h = (right-left)/2.0
    return (((left+right)/2)[:, None]+h[:, None]*points).ravel(), (h[:, None]*weights).ravel()


def refine_local(cuts, level, low, high):
    values = np.unique(cuts)
    for _ in range(level):
        means = (values[:-1] + values[1:])/2
        values = np.sort(np.r_[values, means[(means >= low) & (means <= high)]])
    return values


class Spline:
    def __init__(self, knots, degree):
        self.knots = knots
        self.degree = degree
        self.n = len(knots)-degree-1
        self.basis = BSpline(knots, np.eye(self.n), degree, extrapolate=False)

    def rows(self, points, derivative):
        span = np.clip(np.searchsorted(self.knots, points, side="right")-1,
                       self.degree, self.n-1)
        indices = span[:, None] - self.degree + np.arange(self.degree+1)
        values = self.basis(points, nu=derivative)
        if not np.all(np.isfinite(values)):
            raise ValueError("A basis sample left its chart")
        return indices, values[np.arange(len(points))[:, None], indices]


def tensor(a, b, points, da=0, db=0):
    ia, va = a.rows(points[0], da)
    ib, vb = b.rows(points[1], db)
    columns = ia[:, :, None]*b.n + ib[:, None, :]
    values = va[:, :, None]*vb[:, None, :]
    row_size = values.shape[1]*values.shape[2]
    mat = sparse.csr_matrix((values.ravel(), columns.ravel(),
                             np.arange(len(ia)+1)*row_size), shape=(len(ia), a.n*b.n))
    mat.eliminate_zeros()
    return mat


@dataclass
class Field:
    displacement: dict
    projection: tuple


class Patch:
    def __init__(self, cuts, points, weights, coaming):
        self.basis = tuple(Spline(geometry.spline_knots(q), 3) for q in cuts)
        self.reduced_basis = tuple(Spline(p.knots[1:-1], 2) for p in self.basis)
        self.weights = weights
        self.points = points
        self.components = 3 if coaming else 2
        a, b = self.basis
        support = np.array(tensor(a, b, points).power(2).sum(axis=0)).ravel() > 0
        self.reduction = self.boundary_map(support, coaming)
        self.active_strain = None
        self.bulk = self.field(points, second=coaming)
        self.active_strain = [np.flatnonzero(np.array(phi.power(2).sum(axis=0)).ravel() > 0)
                              for phi in self.bulk.projection]
        self.bulk.projection = tuple(phi[:, idx] for phi, idx in zip(self.bulk.projection, self.active_strain))

    def boundary_map(self, supported, coaming):
        a, b = self.basis
        labels = np.arange(self.components*a.n*b.n).reshape(self.components, a.n, b.n)
        representative = labels.copy()
        prescribed = np.full(labels.shape, np.nan)
        if coaming:
            # The first parameter is z and the second follows the plan curve.
            representative[0, 1, :] = representative[0, 0, :]
            representative[1, 1, :] = representative[1, 0, :]
            representative[0, :, 1] = representative[0, :, 0]
            representative[1, :, -2] = representative[1, :, -1]
            prescribed[1, :, 0] = 0.
            prescribed[0, :, -1] = LOAD_DISPLACEMENT
            prescribed[2, 0, :] = 0.
        else:
            prescribed[0, 0, :] = 0.
            prescribed[0, -1, :] = LOAD_DISPLACEMENT
            prescribed[1, :, 0] = 0.
        uses = np.tile(supported, self.components)
        values = prescribed.ravel()[representative.ravel()]
        free_rows = np.flatnonzero(uses & np.isnan(values))
        fixed_rows = np.flatnonzero(uses & np.isfinite(values) & (values != 0))
        groups, cols = np.unique(representative.ravel()[free_rows], return_inverse=True)
        return sparse.csr_matrix((np.r_[np.ones(len(free_rows)), values[fixed_rows]],
                                  (np.r_[free_rows, fixed_rows],
                                   np.r_[cols, np.full(len(fixed_rows), len(groups))])),
                                 shape=(labels.size, len(groups)+1))

    def field(self, points, second=False, strain=True):
        a, b = self.basis
        ta, tb = self.reduced_basis
        displacement = {}
        terms = [(0,0), (1,0), (0,1)]
        if second:
            terms.extend([(2,0), (1,1), (0,2)])
        m = a.n*b.n
        for du, dv in terms:
            t = tensor(a, b, points, du, dv)
            displacement[du, dv] = tuple(t @ self.reduction[i*m:(i+1)*m]
                                         for i in range(self.components))
        phi = (tensor(ta,b,points), tensor(a,tb,points), tensor(ta,tb,points)) if strain else ()
        if strain and self.active_strain is not None:
            phi = tuple(p[:, use] for p, use in zip(phi, self.active_strain))
        return Field(displacement, phi)


def scale(m, values):
    return m.multiply(np.asarray(values)[:, None]).tocsr()


def deck_strains(field, points, ratio):
    dx, dy = field.displacement[1, 0], field.displacement[0, 1]
    jx,jy = geometry.deck_map(points,ratio,1)
    return (scale(dx[0],1/jx),scale(dy[1],1/jy),
            scale(dx[1],1/jx)+scale(dy[0],1/jy)), jx*jy


def coam_strains(field, q, ratio):
    t0 = geometry.curve(q, ratio, 1)
    t1 = geometry.curve(q, ratio, 2)
    speed = np.sqrt(np.sum(t0*t0, axis=1))
    tau = t0/speed[:, None]
    normal = np.c_[-tau[:,1], tau[:,0]]
    s1 = np.sum(t0*t1,axis=1)/speed
    dz, dq = field.displacement[1, 0], field.displacement[0, 1]
    dzz, dzq, dqq = (field.displacement[k] for k in [(2,0),(1,1),(0,2)])

    def dot(matrix, components):
        return scale(matrix[0], components[:,0]) + scale(matrix[1], components[:,1])

    membrane = (dz[2], scale(dot(dq,tau),1/speed), dot(dz,tau)+scale(dq[2],1/speed))
    bending = (dot(dzz,normal),
               scale(dot(dqq,normal),1/speed**2)-scale(dot(dq,normal),s1/speed**3),
               scale(dot(dzq,normal),2/speed))
    return membrane, bending, speed


def cross_blocks(a, b, weights, c):
    weighted_b = [scale(x, weights) for x in b]
    return [[c[i,j]*(left.T@right) if c[i,j] != 0 else None
             for j,right in enumerate(weighted_b)] for i,left in enumerate(a)]


def project(phi, bm, weights):
    m = sparse.bmat(cross_blocks(phi, phi, weights, ELASTIC), format="csc")
    g = sparse.vstack([sum(x for x in row if x is not None)
                       for row in cross_blocks(phi, bm, weights, ELASTIC)], format="csc")
    diag = np.sqrt(m.diagonal())
    if np.any(np.real(diag) <= 0):
        raise ValueError("Non-positive support in the assumed strain space")
    d = sparse.diags(1/diag)
    z = (1/diag[:, None])*splu((d@m@d).tocsc()).solve((d@g).toarray())
    k = g.T@z
    return (k+k.T)*.5, np.split(z, np.cumsum([p.shape[1] for p in phi])[:-1])


def strain_energy(b, weights):
    return sum(value for row in cross_blocks(b, b, weights, ELASTIC)
               for value in row if value is not None).toarray()


def stress_map(field, projection, bending=None, zeta=0.):
    a = [phi@z for phi,z in zip(field.projection,projection)]
    if bending is not None:
        a = [value-zeta*b.toarray() for value,b in zip(a,bending)]
    return np.einsum("ij,jqn->qin", ELASTIC, a, optimize=True)


def crossings(cuts, first):
    result = []
    maximum = geometry.RIGHT if first == 0 else geometry.B_HATCH
    minimum = geometry.ELL if first == 0 else 0.0
    for line in cuts[(cuts > minimum+1e-8) & (cuts < maximum-1e-8)]:
        f = lambda q: float(geometry.base_curve(q)[first]-line)
        result.append(brentq(f, geometry.LEFT_END, geometry.RIGHT_END))
    return result


def measurement_stations():
    q = np.linspace(.025, .975, 41)
    c = geometry.base_curve(q)
    db = geometry.base_curve(q, 1)
    inward = np.c_[-db[:,1],db[:,0]]/np.linalg.norm(db,axis=1)[:,None]
    deck = (c+SAMPLE_DECK_OFFSET*inward).T
    return q, deck


class Analysis:
    def __init__(self, level):
        self.level = level
        ell, r, b = geometry.ELL, geometry.CORNER, geometry.B_HATCH
        xcuts,ycuts = geometry.deformation_knots()
        x = refine_local(np.r_[xcuts,1500,2850,ell+235,ell+600,ell+950,
                                5400,6300,10500], level, 2700, 6650)
        y = refine_local(np.r_[ycuts,950,4800,5850,b-930,b-625,
                               b-315,b+215,b+575,9800,13200], level, 5500, 9600)
        q = refine_local(geometry.coaming_breaks(), level, -.45,1.65)
        z = refine_local([0,45,100,220,390,geometry.TOP], min(1,level),0,geometry.TOP)
        cp = geometry.cut_quadrature(x,y)
        self.deck = Patch((x,y), (cp.x,cp.y),cp.w,False)
        zq, wz = quadrature(z)
        qq, wq = quadrature(q)
        self.coam = Patch((z,q), (np.repeat(zq,len(qq)),np.tile(qq,len(zq))),
                          (wz[:,None]*wq).ravel(),True)
        interface_bounds = np.unique(np.r_[q,crossings(x,0),crossings(y,1)])
        # Adjacent chart roots can coincide within rounding; use one station.
        interface_bounds = interface_bounds[np.r_[True,np.diff(interface_bounds)>1e-11]]
        self.q, self.w = quadrature(interface_bounds)
        dp = geometry.base_curve(self.q).T
        self.deck_edge = self.deck.field(dp)
        self.coam_edge = self.coam.field((np.zeros_like(self.q),self.q),strain=False)
        self.de = self.deck.reduction.shape[1]-1
        self.ce = self.coam.reduction.shape[1]-1
        self.n = self.de+self.ce
        self.idd = np.r_[np.arange(self.de), self.n]
        self.idc = np.r_[np.arange(self.de,self.n), self.n]
        jumps = []
        for d,c in zip(self.deck_edge.displacement[0,0],self.coam_edge.displacement[0,0][:2]):
            jumps.append(sparse.hstack([d[:,:-1],-c[:,:-1],d[:,-1]-c[:,-1]],format="csr"))
        self.jumps = jumps
        self.sample_q, p = measurement_stations()
        self.sample_deck = self.deck.field(p)
        self.sample_coam = self.coam.field((np.full_like(self.sample_q,SAMPLE_COAMING_Z), self.sample_q),second=True)
        self.calls = 0

    def assemble(self, ratio, mode=None):
        bm, jac = deck_strains(self.deck.bulk,self.deck.points,ratio)
        kd, pd = project(self.deck.bulk.projection,bm,self.deck.weights*jac*geometry.DECK_T)
        bc, bb, speed = coam_strains(self.coam.bulk,self.coam.points[1],ratio)
        wg = 2*self.coam.weights*speed
        kc, pc = project(self.coam.bulk.projection,bc,wg*geometry.COAM_T)
        kc = kc+strain_energy(bb,wg*geometry.COAM_T**3/12)

        tangent = geometry.curve(self.q,ratio,1)
        length = np.sqrt(np.sum(tangent*tangent,axis=1))
        tau = tangent/length[:,None]
        wx = self.w*length
        nx, ny = tau[:,1,None], -tau[:,0,None]
        es = stress_map(self.deck_edge,pd)
        v = [geometry.DECK_T*(nx*es[:,0,:]+ny*es[:,2,:]),
             geometry.DECK_T*(nx*es[:,2,:]+ny*es[:,1,:])]
        g = sum(j.T@(wx[:,None]*f) for j,f in zip(self.jumps,v))
        h = sum(j.T@scale(j,wx) for j in self.jumps).toarray()
        if mode is None:
            adj = kd[:-1,:-1]
            stiffness = np.sqrt(adj.diagonal())
            vl = [f[:,:-1]/stiffness for f in v]
            conormals = sum(f.T@(wx[:,None]*f) for f in vl)
            k_norm = adj/stiffness[:,None]/stiffness[None,:]
            vals, vectors = linalg.eigh(conormals,k_norm,subset_by_index=[self.de-2,self.de-1])
            mu = vectors[:,-1]/stiffness
            gap = (vals[-1]-vals[-2])/vals[-1]
            if not np.isfinite(gap) or gap < 1e-5:
                raise ValueError(f"Leading trace-energy quotient is not simple ({gap})")
            scale_d = float(vals[-1])
        else:
            mu, gap = mode
            a = np.array([f[:,:-1] @ mu for f in v])
            scale_d = np.sum((a*a)*wx)/(mu@kd[:-1,:-1]@mu)
        k = PENALTY_FACTOR*scale_d*h
        k[np.ix_(self.idd,self.idd)] += kd
        k[np.ix_(self.idc,self.idc)] += kc
        k[:,self.idd] -= g
        k[self.idd,:] += g.T
        ds = stress_map(self.sample_deck,pd)
        _, bs, _ = coam_strains(self.sample_coam,self.sample_q,ratio)
        cs0 = stress_map(self.sample_coam,pc,bs,-geometry.COAM_T/2)
        cs1 = stress_map(self.sample_coam,pc,bs,geometry.COAM_T/2)
        return k, (ds,cs0,cs1), (mu,gap), scale_d, (kd,kc,PENALTY_FACTOR*scale_d*wx)

    def reaction(self, bulk, u, derivative=False):
        # The skew work cancels in the total work at equilibrium. Contract
        # the bulk and jump terms separately to avoid cancellation of
        # forces from the large scaled trace penalty.
        kd,kc,weights = bulk
        ud,uc = u[self.idd],u[self.idc]
        ed,ec = kd@ud,kc@uc
        value = ud@ed+uc@ec
        sensitivities = np.zeros(len(u)) if derivative else None
        if derivative:
            sensitivities[self.idd] += ed
            sensitivities[self.idc] += ec
        for j in self.jumps:
            trace = j@u
            line = weights*trace
            value += trace@line
            if derivative:
                sensitivities += j.T@line
        return value/LOAD_DISPLACEMENT, None if not derivative else 2*sensitivities/LOAD_DISPLACEMENT

    def response(self, stress, u):
        values = np.concatenate([s@u[t] for s,t in zip(stress,[self.idd,self.idc,self.idc])])
        vm = np.sqrt(values[:,0]**2+values[:,1]**2-values[:,0]*values[:,1]+3*values[:,2]**2)
        maximum = np.max(vm.real)
        exp = np.exp(RHO*(vm-maximum))
        ks = maximum+np.log(np.sum(exp))/RHO
        return ks, vm, values, exp/np.sum(exp)

    def solve(self, ratio, gradient=True):
        self.calls += 1
        ratio = np.array(ratio,dtype=float)
        k, stress, mode, scale_d, bulk = self.assemble(ratio)
        diag = 1 / np.sqrt(k[:-1,:-1].diagonal())
        lu = linalg.lu_factor(diag[:,None]*k[:-1,:-1]*diag)
        dofs = -diag*linalg.lu_solve(lu,diag*k[:-1,-1])
        u = np.r_[dofs,1.]
        force,force_derivative = self.reaction(bulk,u,gradient)
        resid = np.linalg.norm((k@u)[:-1])/np.linalg.norm(k[:-1,-1])
        if resid > 1e-9:
            raise ValueError(f"Displacement equilibrium residual {resid}")
        ks, vm, s, exp = self.response(stress,u)
        n = len(self.sample_q)
        result = {
            "ratio": ratio.tolist(), "level": self.level, "free_dofs": self.n,
            "ks_MPa": float(ks), "deck_peak_MPa": float(vm[:n].max()),
            "coaming_peak_MPa": float(vm[n:].max()),
            "reaction_N": float(force), "relative_equilibrium_residual": float(resid),
            "calibration_scale": scale_d, "calibration_spectral_gap": float(mode[1]),
            "maximum_translation_jump_mm": float(np.linalg.norm(
                np.column_stack([j@u for j in self.jumps]),axis=1).max()),
            "sample_von_mises_MPa": vm.tolist(),
        }
        if gradient:
            h = 1e-26
            sensitivities = np.c_[(2*s[:,0]-s[:,1])/2,(2*s[:,1]-s[:,0])/2,3*s[:,2]]
            weights = sensitivities*(exp/vm)[:,None]
            ds = np.zeros(self.n+1)
            for i,(op,select) in enumerate(zip(stress,[self.idd,self.idc,self.idc])):
                ds[select] += np.einsum("qi,qin->n",weights[i*n:(i+1)*n,:],op)
            rhs = np.column_stack([ds[:-1],force_derivative[:-1]])
            adjoint = diag[:,None]*linalg.lu_solve(lu,diag[:,None]*rhs,trans=1)
            total, explicit_ks, calibration_grad = [], [], []
            for perturbation in np.eye(len(ratio))*(1j*h):
                kc, sc, _, eta, bulk_complex = self.assemble(ratio+perturbation,mode=mode)
                explicit = np.array([self.response(sc,u)[0].imag/h,
                                     self.reaction(bulk_complex,u)[0].imag/h])
                total.append(explicit-adjoint.T@(kc.imag@u)[:-1]/h)
                explicit_ks.append(float(explicit[0]))
                calibration_grad.append(float(eta.imag/h))
            total = np.array(total).T
            result.update({
                "ks_derivative_MPa": total[0].tolist(), "reaction_derivative_N": total[1].tolist(),
                "explicit_ks_derivative_MPa": explicit_ks,
                "calibration_scale_derivative": calibration_grad,
            })
        return result


def geometry_margins(shape, stations, initial_cut, seat_shift_limit):
    move = (geometry.curve(stations,shape)-geometry.base_curve(stations))/seat_shift_limit
    curvature = geometry.signed_curvature(stations,shape)*geometry.MIN_RADIUS
    x,y = geometry.curve(.5,shape)
    clear = np.array([geometry.CARGO_INSET-(x-geometry.ELL),geometry.CARGO_INSET-(geometry.B_HATCH-y)])
    clear = (clear-geometry.COAM_T/2-geometry.MIN_CARGO_GAP)/geometry.CORNER
    return np.r_[1.-geometry.swept_corner_area(shape)/initial_cut,clear,
                 1.-np.sum(move**2,axis=1),1.+curvature,-curvature]


def geometry_jacobian(shape, stations, initial_cut, seat_shift_limit):
    h = 1e-25
    return np.column_stack([geometry_margins(shape+d,stations,initial_cut,seat_shift_limit).imag/h
                            for d in np.eye(len(shape))*(1j*h)])


def run(level, optimize, family, seat_shift_limit=geometry.MAX_SETBACK, objective_tolerance=1e-9):
    x0 = np.array([1.,1.] if family=="axis" else [1.,1.,0.,0.])
    model = Analysis(level)
    initial = model.solve(x0)
    lower, upper = geometry.ratio_bounds(seat_shift_limit)
    bounds = [(lower,upper)]*2+[(-geometry.LOCAL_LIMIT,geometry.LOCAL_LIMIT)]*(len(x0)-2)
    low, high = np.asarray(bounds).T
    history = [initial]
    if not optimize:
        return {"baseline": initial}
    mid = x0+min(1.,seat_shift_limit/geometry.MAX_SETBACK)*np.array(
        [.055,-.078] if family=="axis" else [.055,-.078,.012,-.009])
    check = model.solve(mid)
    h = 4e-4
    sides = [(model.solve(mid-delta,False),model.solve(mid+delta,False)) for delta in np.eye(len(x0))*h]
    fd = {}
    for name, dname in [("ks_MPa","ks_derivative_MPa"),("reaction_N","reaction_derivative_N")]:
        slope = np.array([(plus[name]-minus[name])/(2*h) for minus,plus in sides])
        exact = np.asarray(check[dname])
        error = float(np.linalg.norm(slope-exact)/max(1.,np.linalg.norm(exact)))
        fd[name] = {"adjoint": check[dname], "difference": slope.tolist(), "relative_error": error}
        if error > 1e-4:
            raise ValueError(f"Gradient mismatch {name}: {error}")
    target = MIN_FORCE_RATIO*initial["reaction_N"]

    def state(x):
        if not np.allclose(x,history[-1]["ratio"],atol=1e-12,rtol=0.):
            history.append(model.solve(x))
            print("trial", x.tolist(),history[-1]["ks_MPa"],history[-1]["reaction_N"],flush=True)
        return history[-1]

    spans = geometry.rounded_spans()
    stations = np.unique(np.concatenate([np.linspace(a,b,17) for a,b in zip(spans[:-1],spans[1:])]))[1:-1]
    initial_cut = geometry.swept_corner_area(x0)
    for _ in range(5):
        obj = minimize(lambda x: state(x)["ks_MPa"]/initial["ks_MPa"], x0,
                       jac=lambda x: np.array(state(x)["ks_derivative_MPa"])/initial["ks_MPa"],
                       method="SLSQP", bounds=bounds, constraints=[{
                           "type":"ineq", "fun":lambda x: (state(x)["reaction_N"]-target)/target,
                           "jac":lambda x: np.array(state(x)["reaction_derivative_N"])/target,
                       },{
                           "type":"ineq", "fun":lambda x: geometry_margins(x,stations,initial_cut,seat_shift_limit),
                           "jac":lambda x: geometry_jacobian(x,stations,initial_cut,seat_shift_limit),
                       }], options={"maxiter":48,"ftol":objective_tolerance})
        if not obj.success:
            raise ValueError(f"SLSQP did not converge: {obj.message}")
        physical = geometry.fit_metrics(obj.x,seat_shift_limit)
        extra = []
        if physical["maximum_seating_line_shift_mm"]>seat_shift_limit+1e-6:
            extra.append(physical["maximum_seating_line_shift_at_q"])
        if physical["minimum_mid_surface_radius_mm"]<geometry.MIN_RADIUS-1e-6:
            extra.append(physical["minimum_radius_at_q"])
        if physical["maximum_signed_curvature_per_mm"]>1e-9:
            extra.append(physical["maximum_signed_curvature_at_q"])
        if not extra:
            break
        x0 = obj.x
        stations = np.unique(np.r_[stations,extra])
    else:
        raise ValueError("Continuous corner feasibility failed to converge")
    optimum = model.solve(obj.x)
    if optimum["reaction_N"] < target*(1.-1e-8) or geometry.swept_corner_area(obj.x)>initial_cut*(1.+1e-9):
        raise ValueError("Endpoint violates axial resistance or opening-area constraint")
    margins = np.r_[obj.x-low, high-obj.x, geometry_margins(obj.x,stations,initial_cut,seat_shift_limit),
                    optimum["reaction_N"]/target-1]
    gradients = np.vstack([np.eye(len(x0)),-np.eye(len(x0)),geometry_jacobian(obj.x,stations,initial_cut,seat_shift_limit),
                           np.array(optimum["reaction_derivative_N"])/target])
    gradient = np.array(optimum["ks_derivative_MPa"])/initial["ks_MPa"]
    active = margins<5e-7
    _, kkt = nnls(gradients[active].T,gradient) if active.any() else ([],np.linalg.norm(gradient))
    if kkt > 1e-6 or margins.min() < -1e-8:
        raise ValueError(f"Independent reduced KKT check failed {kkt}, relative margin {margins.min()}")
    return {
        "baseline": initial, "optimized": optimum,
        "seat_shift_limit_mm": seat_shift_limit,
        "normalized_objective_tolerance": objective_tolerance,
        "design_bounds": bounds, "minimum_reaction_N": target, "family":family,
        "finite_difference_check": fd, "checked_at_ratio": mid.tolist(), "difference_step": h,
        "baseline_geometry": geometry.fit_metrics([1.,1.],seat_shift_limit),
        "optimized_geometry": physical,
        "kkt_residual": float(kkt), "minimum_constraint_margin": float(margins.min()),
        "all_state_calls": model.calls, "search_states": len(history), "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--level",type=int,default=0)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--evaluate",nargs="+",type=float)
    parser.add_argument("--family",choices=("axis","local"),default="local")
    parser.add_argument("--seat-shift-limit",type=float,default=geometry.MAX_SETBACK,metavar="MM")
    parser.add_argument("--objective-tolerance",type=float,default=1e-9)
    args = parser.parse_args()
    if not math.isfinite(args.seat_shift_limit) or args.seat_shift_limit<=0.:
        parser.error("choose a finite positive seat shift limit")
    if not math.isfinite(args.objective_tolerance) or args.objective_tolerance<=0.:
        parser.error("choose a finite positive objective tolerance")
    if args.evaluate:
        data = {"evaluated": Analysis(args.level).solve(args.evaluate,False)}
        print({k:v for k,v in data["evaluated"].items() if k!="sample_von_mises_MPa"})
    else:
        data = run(args.level, not args.baseline,args.family,args.seat_shift_limit,args.objective_tolerance)
    for name in ("baseline","optimized"):
        if name in data:
            print(name,{k:v for k,v in data[name].items() if k!="sample_von_mises_MPa"})
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
