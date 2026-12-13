"""One reviewed motion OR jaw command, followed by stopped-world views with stamp-match status. Never chains dependent actions."""
from kinex.lib import landmarks as _lm, stages as _st


def _sides(views):
    if not isinstance(views,(list,tuple)) or not 1 <= len(views) <= 2:
        raise ValueError('views must list one or two wrist sides; no command sent')
    result=tuple(_st._side(s) for s in views)
    if len(set(result)) != len(result):
        raise ValueError('duplicate wrist in views; no command sent')
    return result


async def move_view(plan, *, settle=.1, views=('left','right')):
    """Move one reviewed stages.Plan or [L,R] for disjoint motions; then snapshot specified wrists plus head. Returns (report,images) for finish(report,file=images), including action feedback. Does not plan, grasp or judge retention. On post-motion view failure inspect with snapshot only, never resend. Terminal interruption propagates."""
    return await _run('move_view', views, _st.move, (plan,), settle)


async def grip_view(side, value, *, settle=.22, views=('left','right')):
    """Set ONE normalized jaw opening; then snapshot specified wrists plus head. Returns (report,images) for finish(report,file=images), with measured jaw feedback. Does not lift, release the other hand, or retreat. Terminal interruption propagates."""
    return await _run('grip_view', views, _st.grip, (side,value), settle)


async def _run(name, views, operation, params, settle):
    with _st._outcome(name) as log:
        log['phase']='preflight'
        sides=_sides(views)
        log.update(views=list(sides),phase='action')
        feedback=await operation(*params,settle=settle)
        log.update(phase='snapshot', action_returned=True)
        try:
            report,images=await _lm.snapshot(*sides)
        except Exception as exc:
            raise RuntimeError(f'action already returned; DO NOT resend: snapshot reported {exc}; on terminal send nothing, on lost feedback stop first') from exc
        return dict(feedback=feedback,**report),images
