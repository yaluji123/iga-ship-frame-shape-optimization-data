"""Build an independent conforming shell mesh and compare registered stresses."""

import argparse
import json
import math
from pathlib import Path

import gmsh
import matplotlib.tri as tri
import numpy as np
from scipy.interpolate import BSpline

import hatch_geometry as geometry


def mesh(shape, h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    try:
        gmsh.model.add("Trimmed deck sector and coaming")
        occ = gmsh.model.occ
        knots, coeff, degree = geometry.geometry_control_net(shape)
        unique, multiplicities = np.unique(knots,return_counts=True)
        control = [occ.addPoint(x,y,0.) for x,y in coeff]
        edge = occ.addBSpline(control,degree=degree,knots=unique.tolist(),
                              multiplicities=multiplicities.tolist())
        g = occ.addPoint(0.,0.,0.)
        j = occ.addPoint(geometry.RIGHT,geometry.B,0.)
        hpt = occ.addPoint(0.,geometry.B,0.)
        line0 = occ.addLine(g,control[0])
        line1 = occ.addLine(control[-1],j)
        line2 = occ.addLine(j,hpt)
        line3 = occ.addLine(hpt,g)
        deck = occ.addPlaneSurface([occ.addCurveLoop([line0,edge,line1,line2,line3])])
        sides = []
        layers = [max(4,math.ceil(240./h*1.5)), max(4,math.ceil(360./h*.55))]
        for offset in (geometry.TOP,geometry.BOTTOM):
            patch = occ.extrude([(1,edge)],0.,0.,offset,numElements=layers,
                                heights=[.4,1.],recombine=True)
            side, = (tag for dim,tag in patch if dim==2)
            sides.append(side)
        occ.synchronize()
        xyz = gmsh.model.getValue(1,edge,np.linspace(unique[0],unique[-1],201))
        checked = BSpline(knots,coeff,degree)(np.linspace(unique[0],unique[-1],201))
        geom_gap = np.max(np.linalg.norm(xyz.reshape(-1,3)[:,:2]-checked,axis=1))
        if geom_gap > 1e-7:
            raise ValueError(f"Independent CAD curve does not coincide with the spline {geom_gap}")

        gmsh.option.setNumber("Mesh.MeshSizeFromPoints",0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary",0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",0)
        field = gmsh.model.mesh.field
        size = field.add("MathEval")
        x, y = geometry.ELL,geometry.B_HATCH
        field.setString(size,"F",f"Min({max(210.,4*h)},{h}+0.135*Max(0,Sqrt((x-{x})^2+(y-{y})^2)-1800))")
        field.setAsBackgroundMesh(size)
        gmsh.model.mesh.generate(2)
        labs, coord, _ = gmsh.model.mesh.getNodes()
        elem_tags, flat = gmsh.model.mesh.getElementsByType(2,deck)
        if not len(elem_tags):
            raise ValueError("Deck did not mesh")
        triangles = flat.reshape(-1,3)
        groups = [gmsh.model.mesh.getElementsByType(3,tag)[1].reshape(-1,4) for tag in sides]
        for tag in sides:
            unexpected,_ = gmsh.model.mesh.getElementsByType(2,tag)
            if len(unexpected):
                raise ValueError("The coaming requires a structured quadrilateral mesh")
        all_quads = np.vstack(groups)
        keep = np.unique(np.r_[triangles.ravel(),all_quads.ravel()])
        order = np.argsort(labs)
        coord = coord.reshape(-1,3)[order][np.searchsorted(labs[order],keep)]
        triangles = np.searchsorted(keep,triangles)
        all_quads = np.searchsorted(keep,all_quads)
        p = coord[triangles]
        sign = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])[:,2]
        triangles[sign<0] = triangles[sign<0][:,[0,2,1]]

        ix = np.unique(all_quads)
        q = np.full(len(keep),np.nan)
        coam_footprint = coord[ix].copy()
        coam_footprint[:,2] = 0.
        parameter = gmsh.model.getParametrization(1,edge,coam_footprint.ravel())
        check = geometry.curve(parameter,shape)
        error = np.max(np.linalg.norm(check-coam_footprint[:,:2],axis=1))
        if error > 1e-5:
            raise ValueError(f"Failed to register coaming mesh stations {error}")
        q[ix] = parameter
        param = np.c_[coord[:,2],q]
        p = param[all_quads]
        sign = np.cross(p[:,1]-p[:,0],p[:,3]-p[:,0])
        if np.any(abs(sign) < 1e-10):
            raise ValueError("Degenerate coaming mesh cells")
        all_quads[sign<0] = all_quads[sign<0][:,[0,3,2,1]]
        seam = np.intersect1d(np.unique(triangles),ix)
        seam_mesh, _, _ = gmsh.model.mesh.getNodes(1,edge,includeBoundary=True)
        if not np.array_equal(keep[seam],np.sort(seam_mesh)) or len(seam)<10:
            raise ValueError("Deck and coaming do not share all junction nodes")
        return coord,triangles,all_quads,q,geom_gap
    finally:
        gmsh.finalize()


def card(handle,name,labels):
    handle.write(f"*Nset,nset={name}\n")
    for j in range(0,len(labels),12):
        handle.write(", ".join(str(x) for x in labels[j:j+12])+"\n")


def prepare(folder,shape,h,seat_shift_limit=geometry.MAX_SETBACK):
    coord, triangles, quads, q, gap = mesh(shape,h)
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"case.inp").open("w",encoding="ascii") as f:
        f.write("*Heading\nCoamed hatch shape\n*Node\n")
        for n,(x,y,z) in enumerate(coord,start=1):
            f.write(f"{n},{x:.14g},{y:.14g},{z:.14g}\n")
        count = 1
        for label,group,etype in (("Deck",triangles,"S3"),("Coaming",quads,"S4")):
            f.write(f"*Element,type={etype},elset={label}\n")
            for element in group:
                f.write(str(count)+","+",".join(map(str,element+1))+"\n")
                count += 1
        f.write("*Material,name=Steel\n*Elastic\n206000.,0.3\n"
                f"*Shell Section,elset=Deck,material=Steel\n{geometry.DECK_T},3\n"
                f"*Shell Section,elset=Coaming,material=Steel\n{geometry.COAM_T},3\n")
        tol=1e-7
        card(f,"Left",np.flatnonzero(abs(coord[:,0])<tol)+1)
        card(f,"Bottom",np.flatnonzero(abs(coord[:,1])<tol)+1)
        card(f,"Right",np.flatnonzero(abs(coord[:,0]-geometry.RIGHT)<tol)+1)
        anchor=np.flatnonzero(np.linalg.norm(coord,axis=1)<tol)
        if len(anchor)!=1:
            raise ValueError("Out-of-plane rigid mode anchor not found")
        card(f,"Anchor",anchor+1)
        f.write("*Boundary\nLeft,XSYMM\nBottom,YSYMM\nRight,5,6,0.\nAnchor,3,3,0.\n"
                "*Step,name=Axial,perturbation\n*Static\n*Boundary\nRight,1,1,2.\n"
                "*Output,field\n*Node Output\nRF,U\n*Element Output\nS\n*End Step\n")
    np.savez_compressed(folder/"mesh.npz",xyz=coord,triangles=triangles,quads=quads,q=q)
    (folder/"input.json").write_text(json.dumps({
        "shape":shape,"near_size_mm":h,"elements_deck":len(triangles),"elements_coaming":len(quads),
        "nodes":len(coord),"pcurve_max_gap_mm":gap,"seat_shift_limit_mm":seat_shift_limit,
        "fit":geometry.fit_metrics(shape,seat_shift_limit),
    },indent=2)+"\n",encoding="utf8")


def registered(folder):
    with np.load(folder/"mesh.npz") as mesh_data:
        coord, ts, quads, q = [mesh_data[k] for k in ("xyz","triangles","quads","q")]
    meta = json.loads((folder/"input.json").read_text())
    raw = json.loads((folder/"nodal_stress.json").read_text())
    from hatch_iga import measurement_stations, SAMPLE_COAMING_Z, RHO
    target_q, deck = measurement_stations()
    px,py = geometry.deck_map(deck,meta["shape"])

    def probe(mesh_coordinates,elements,samplesx,samplesy,values,face):
        labels, inv = np.unique(elements,return_inverse=True)
        points = mesh_coordinates[labels]
        connectivity = inv.reshape(-1,3)
        p = points[connectivity]
        sign = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        connectivity[sign<0] = connectivity[sign<0][:,[0,2,1]]
        triangulation = tri.Triangulation(points[:,0],points[:,1],connectivity)
        interpolator = tri.LinearTriInterpolator(triangulation,[values[str(n+1)][face] for n in labels])
        stress = interpolator(samplesx,samplesy)
        if np.ma.is_masked(stress) or not np.all(np.isfinite(stress)):
            raise ValueError("Matched stress probe outside the discretized shell")
        return np.asarray(stress)

    values = raw["plate_von_mises_MPa"]
    deck_vm = (probe(coord[:,:2],ts,px,py,values,-1)+probe(coord[:,:2],ts,px,py,values,0))/2
    upper = quads[coord[quads,2].min(axis=1)>=-1e-8]
    ctri = np.vstack([upper[:,[0,1,2]],upper[:,[0,2,3]]])
    if np.any(np.isnan(q[np.unique(ctri)])):
        raise ValueError("Coaming probes require exact registered stations")
    param = np.c_[q,coord[:,2]]
    z = np.full_like(target_q,SAMPLE_COAMING_Z)
    values = raw["coaming_von_mises_MPa"]
    c0,c1 = [probe(param,ctri,target_q,z,values,i) for i in (0,1)]
    samples = np.r_[deck_vm,c0,c1]
    a = samples.max()
    meta["computed"] = {
        "ks_MPa":float(a+np.log(np.exp(RHO*(samples-a)).sum())/RHO),
        "deck_peak_MPa":float(deck_vm.max()),
        "coaming_peak_MPa":float(max(c0.max(),c1.max())),
        "reaction_N":raw["reaction_N"], "equilibrium_N":raw["equilibrium_N"],
        "sample_von_mises_MPa":samples.tolist(),
    }
    (folder/"result.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in meta["computed"].items() if k!="sample_von_mises_MPa"})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--shape",nargs="+",type=float,default=[1.,1.])
    parser.add_argument("--near",type=float,default=50.)
    parser.add_argument("--seat-shift-limit",type=float,default=geometry.MAX_SETBACK,metavar="MM")
    parser.add_argument("--register",action="store_true")
    args=parser.parse_args()
    if args.register:
        registered(args.folder)
    else:
        prepare(args.folder,args.shape,args.near,args.seat_shift_limit)
