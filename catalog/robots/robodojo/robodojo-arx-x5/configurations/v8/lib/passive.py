"""Watch a time sequence without moving the robot; sampling advances the stepped scene."""
from numbers import Integral
from kinex import world
from kinex.lib import landmarks as _lm, stages as _s


from kinex.lib.contact_stages import _checked_args


@_checked_args('passive_frames')
async def frames(camera, count, interval):
    """Wait then take a native image, count times; return (actual exposure_ns list, images).

    For a motionless observer of a demonstration already in progress. Inspect the
    initial image first. count 1..16 per batch, interval positive sim seconds;
    don't wait past an upcoming decision or an event too quick to distinguish.
    finish(times,file=images) in your program. A failed read AFTER a wait does not
    roll back time: inspect at current clock; never repeat that interval blindly.
    """
    with _s._outcome('passive_frames') as log:
        if camera not in ('head_camera','left_camera','right_camera'):
            raise ValueError('use a declared tabletop RGB camera')
        if not isinstance(count,Integral) or isinstance(count,bool) or not 1<=count<=16:
            raise ValueError('use 1..16 exposures per batch; inspect before continuing')
        dt=_s._number(interval)
        if dt<=0:
            raise ValueError('need a positive interval; use snapshot for the current frame')
        prev=round(1e9*(await world.now()).time_s)
        stamps,images=[],[]
        log.update(camera=camera,interval=dt,exposure_ns=stamps)
        for k in range(count):
            log.update(sample=k+1,phase='wait')
            await world.wait(dt)
            log['phase']='read'
            im=await _lm._fresh(camera,'image'); t=_lm._stamp(im)
            now=(await world.now()).time_s
            if abs(round(now*1e9)-t)>1 or t<=prev:
                raise RuntimeError(f'sample {k+1}: exposure {t} ns at {now:g} s; inspect fresh frame at current time, do not replay wait')
            stamps.append(t);images.append(im);prev=t
        return stamps,images
