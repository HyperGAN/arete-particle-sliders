"""Expose the native constructor without changing source-bound FULL/RAW factories."""
from hashlib import sha256
import json
from pathlib import Path

from particle_sliders.response import ResponseBackend
from arete_native import lifecycle


# The original training modules retain their own exact byte checks. These
# additions come from the installed Export v2 backport and affect delivery only.
EXPORT_SOURCES = {
    "isolation.py": "3d679b2cf02b902db7fa7bf36749b9382fcc4b18d6220cc56a3b001dd07db5a8",
    "export_v2.py": "7c65140c04f3604631a616fd08bc973cd079aa1fd2afcf804b21c1c3d9fbc84a",
    "export_receipt.py": "1a98470220ee42197d29764574cad5b2e811f9b201eee4d65229c15b28a0955d",
}


class NativeTraining(ResponseBackend):
    @staticmethod
    def open_training(config, *, resume=None):
        import particle_sliders
        root = Path(particle_sliders.__file__).parent
        for name, expected in EXPORT_SOURCES.items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Installed delivery source differs: {name}")
        return lifecycle.open_training(config, resume=resume)


TRAINING = NativeTraining(**vars(lifecycle.TRAINING))


def train(config_path, output, *, resume=None, stop_after=None):
    """Keep the installed command's per-update FULL files and RAW.pt name."""
    from particle_sliders.execution.session_worker import deliver_native, export_policy, save_checkpoint
    from particle_sliders.lifecycle import SessionConfig

    config = SessionConfig.from_dict(json.loads(config_path.read_text()))
    policy = export_policy(None, resume)
    output.mkdir(parents=True, exist_ok=False)
    with TRAINING.open_training(config, resume=resume) as session:
        def saved(metrics):
            path = output / f"FULL-{metrics['step']:06d}.pt"
            save_checkpoint(session, path, policy)

        session.train(stop_after=stop_after, on_step=saved)
        full = output / f"FULL-{session.game.completed_steps:06d}.pt"
        deliver_native(session, output / "RAW.pt", checkpoint=full, policy=policy)
