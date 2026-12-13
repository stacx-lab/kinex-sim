"""Stopped-world inspection at an existing manipulation boundary; no commands or waits on simulation time."""
import asyncio
import json
from numbers import Integral
from inspect import signature

from kinex import device, lib, world
from kinex.lib import stages as _st


def _stamp(message):
    t = message.header.stamp
    if not all(isinstance(v, Integral) and not isinstance(v, bool) for v in (t.sec, t.nanosec)) or not 0 <= t.nanosec < 10**9:
        raise ValueError('invalid acquisition stamp; inspect fresh feedback')
    return int(t.sec)*10**9 + int(t.nanosec)


def _detail_inputs(frame, box, zoom=3):
    return frame, box, zoom


def detail(*args, **kwargs):
    """Crop a paused RGB camera message, return a temporary PNG path (display only).

    box=(left,top,right,bottom) in native pixels, right/bottom exclusive. Pick
    (u,v) in enlarged image -> (left+u//zoom,top+v//zoom) for native rays.
    No device read, motion, extra resolution or metric depth estimate.
    """
    import tempfile
    from pathlib import Path
    import numpy as np
    with _st._outcome('detail') as log:
        frame,box,zoom=_detail_inputs(*args,**kwargs)
        from PIL import Image
        arr=lib.images.image_array(frame)
        if arr.ndim!=3 or arr.shape[2]!=3 or arr.dtype!=np.uint8:
            raise ValueError(f'expected RGB camera pixels, got {arr.shape} {arr.dtype}; inspect original image')
        h,w=arr.shape[:2]; l,t,r,b=box
        if not all(isinstance(k,Integral) and not isinstance(k,bool) for k in (l,t,r,b,zoom)):
            raise ValueError('use integer native pixel edges and a positive integer display scale')
        l,t,r,b,z=map(int,(l,t,r,b,zoom)); log.update(native_wh=[w,h],box=[l,t,r,b],zoom=z)
        if not (0<=l<r<=w and 0<=t<b<=h and z>=1 and max(r-l,b-t)*z<=2048):
            raise ValueError('check box against native image bounds or reduce detail to 2048 pixels per side')
        pixels=arr[t:b,l:r].repeat(z,axis=0).repeat(z,axis=1)
        with tempfile.NamedTemporaryFile(suffix='.png',delete=False) as f:
            try: Image.fromarray(pixels).save(f,format='PNG')
            except Exception:
                Path(f.name).unlink(missing_ok=True)
                raise
        log['path']=f.name
        return f.name


detail.__signature__ = signature(_detail_inputs)


async def _fresh(name, op):
    channel = device(name).topic(op, depth=1)
    channel.close()
    return await channel.next()


async def snapshot(*sides):
    """Inspect head + specified wrist(s), jaw openings and measured model-ordered joints at rest.

    report, images = await snapshot('left','right'); finish(report, file=images).
    With no arguments, inspect both arms in left, right order; never moves.
    Call in a stationary stepped world with sole ownership; no commands, settling
    or simulation wait. Exposure times are included so mismatched frames aren't
    silently paired. A mismatch is still useful for looking, not metric stereo.
    No object detector, retention verdict or authorization to advance.
    """
    with _st._outcome('snapshot') as record:
        sides = sides or ('left', 'right')
        if not 1 <= len(sides) <= 2 or len(set(sides)) != len(sides):
            raise ValueError('specify one or two distinct arm sides')
        for side in sides:
            _st._side(side)
        record['sides'] = list(sides)
        clock = await world.now()
        reads = [_fresh('head_camera', 'image')]
        for side in sides:
            reads.extend((_fresh(side+'_camera', 'image'), _fresh(side+'_arm', 'joint_state'),
                          _fresh(side+'_gripper', 'joint_state')))
        head, *rest = await asyncio.gather(*reads)
        ns = _stamp(head)
        report = dict(head_ns=ns, world_s=clock.time_s, used_s=clock.used_s, limit_s=clock.max_s,
                      view_order=['head', *sides], arms={})
        images = [head]
        stamps = [ns]
        for i, side in enumerate(sides):
            image, arm, jaw = rest[i*3:i*3+3]
            names = tuple(lib.kinematics.joint_model(side+'_arm').names)
            measured = dict(zip(arm.name, arm.position, strict=True))
            if set(names) != measured.keys() or len(measured) != len(arm.name):
                raise ValueError(f'{side}: joint_state {list(arm.name)} vs model {list(names)}; do not use for FK')
            if list(jaw.name) != [side+'_gripper'] or len(jaw.position) != 1:
                raise ValueError(f'{side}: unexpected gripper feedback {list(jaw.name)}')
            a = report['arms'][side] = dict(wrist_ns=_stamp(image), joint_ns=_stamp(arm), jaw_ns=_stamp(jaw),
                                            q=[_st._number(measured[n]) for n in names], opening=_st._number(jaw.position[0]))
            stamps.extend([a['wrist_ns'], a['joint_ns'], a['jaw_ns']]); images.append(image)
        report['matched_to_paused_clock'] = all(abs(t-round(clock.time_s*1e9)) <= 1 for t in stamps)
        if not report['matched_to_paused_clock']:
            report['warning'] = 'Stamp mismatch; inspect the views separately. Reacquire at a settled pose before combining pixels with FK.'
        record.update(report)
        return report, images
