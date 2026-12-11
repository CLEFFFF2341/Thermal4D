"""Fixed-weight thermal observation schedules; no changes to RGB or geometry."""


def observation(mode: str, batch_size: int, rgb_slot: int):
    """Return (RGB source slot, fraction of thermal weight), or no observation."""
    if mode not in ('first', 'paired', 'repeat_first'):
        raise ValueError(f'Unknown thermal batch mode: {mode}')
    if batch_size < 1 or not 0 <= rgb_slot < batch_size:
        raise ValueError('Invalid batch size or RGB slot')
    if mode == 'first':
        return (0, 1.0) if rgb_slot == 0 else None
    return (rgb_slot if mode == 'paired' else 0, 1.0 / batch_size)
