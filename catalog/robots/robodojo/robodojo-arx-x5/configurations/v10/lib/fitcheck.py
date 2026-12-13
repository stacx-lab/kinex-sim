"""Compare directed ends, material progress, or planar coverage of measured landmarks. No actuation."""
import math
import numpy as np
from kinex.lib.tabletop import _operation, _vec


@_operation
def compare_ends(current_a, current_b, target_a, target_b):
    """Return target-minus-current residual at each labeled end in one metric XY frame.

    Match A to A (e.g. near corner to near corner) and B to B. Project each
    feature at its own measured height before comparing. The target A->B axis
    defines positive along; its left normal defines positive across. Residuals
    and lengths in input units (world metres); turn_deg is signed CCW from
    current to target. This is NOT a grasp pose, depth or containment test.
    Unequal spans can represent different-sized parts, not a yaw error.
    Returns None and a diagnostic on invalid/unresolved inputs. No sensing.
    """
    a,b,c,d=(_vec(v,2) for v in (current_a,current_b,target_a,target_b))
    source, target=b-a,d-c
    lengths=[math.hypot(*v) for v in (source,target)]
    if min(lengths)<=0:
        raise ValueError(f'unresolved end pair (spans {lengths}); mark distinct corresponding ends before comparing')
    u=target/lengths[1];v=np.array([-u[1],u[0]])
    err=np.array([c-a,d-b]);along=err@u;across=err@v
    s=source/lengths[0]
    return dict(end_delta_xy=err.tolist(), center_delta_xy=err.mean(axis=0).tolist(),
                end_along=along.tolist(), end_across=across.tolist(), spans=lengths,
                turn_deg=math.degrees(math.atan2(s[0]*u[1]-s[1]*u[0],s@u)))


@_operation
def axial_progress(start_a, end_a, start_b, end_b, tool_before, tool_after, axis):
    """Project travel of two labeled material points and one tool point onto axis.

    All six positions are measured XYZ in one fixed frame and length unit.
    axis points toward intended advance. Positive tool_minus_end means the
    tool advanced farther in that direction. Array entries are [A,B]. Not a
    contact test: support, relative rotation and transverse motion are separate.
    Returns None plus a diagnostic for invalid input; never acts.
    """
    a0,a1,b0,b1,t0,t1,direction=(_vec(v,3) for v in
        (start_a,end_a,start_b,end_b,tool_before,tool_after,axis))
    scale=np.max(np.abs(direction))
    if scale==0:
        raise ValueError('axis has length zero; re-register the insertion direction in the measured frame')
    u=direction/scale
    u/=np.linalg.norm(u)
    ends=np.array([(a1-a0)@u,(b1-b0)@u]); tool=float((t1-t0)@u)
    return dict(end_advance=ends.tolist(),tool_advance=tool,tool_minus_end=(tool-ends).tolist())


@_operation
def quad_margins(boundary_xy, sample_xy):
    """Signed planar margins (metres) of marked samples inside four cyclic corners, one per edge.

    For covering a mark, boundary = measured flat load's outer corners, samples = saved target corners. For fitting INSIDE, reverse the roles. Project each feature at its own height into the same world XY first. Supply a convex quad ordered around its perimeter in either direction; never sort corners by u. Positive = inside that edge; negative = protrusion. Reports minimum and corresponding sample index per edge; repeat at plausible click/height errors. Not a 3-D fit, correctness or collision certificate. None + diagnostic if geometry invalid. No sensing or motion.
    """
    if not all(isinstance(v,(list,tuple,np.ndarray)) for v in (boundary_xy,sample_xy)):
        raise ValueError('require ordered arrays of XY points, not a set or mapping')
    q = np.asarray([_vec(p,2) for p in boundary_xy]); s = np.asarray([_vec(p,2) for p in sample_xy])
    if len(q) != 4 or len(s) == 0:
        raise ValueError(f'marked {len(q)} boundary corners and {len(s)} samples; supply four ordered corners and at least one point to check')
    e = np.roll(q,-1,axis=0)-q
    turn = e[:,0]*np.roll(e[:,1],-1) - e[:,1]*np.roll(e[:,0],-1)
    if not (np.all(turn>0) or np.all(turn<0)):
        raise ValueError(f'corner crosses {turn.tolist()} do not bound a strictly convex quadrilateral; re-mark distinct corners in cyclic order')
    normal = np.sign(turn[0])*np.column_stack((-e[:,1],e[:,0])) / np.hypot(e[:,0],e[:,1])[:,None]
    m = np.einsum('epd,ed->ep', s[None,:,:]-q[:,None,:], normal)
    return dict(edge_margin_m=m.min(axis=1).tolist(), sample_at_min=m.argmin(axis=1).tolist(), min_margin_m=float(m.min()))
