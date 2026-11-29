"""Open weighted unions on the existing native generation command."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    from arete_native.cli import main as original

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "generate":
        return original(argv)
    parser = argparse.ArgumentParser(prog="arete-native-slider generate")
    for key in ("artifact", "local-options", "request", "output"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args(argv[1:])
    if Path(args.artifact).suffix != ".safetensors":
        return original(argv)
    from particle_slider_merging.union import is_union
    if not is_union(args.artifact):
        return original(argv)

    from .merge import merge

    request = json.loads(Path(args.request).read_text())
    options = json.loads(Path(args.local_options).read_text())
    strength = request.pop("strength", 1.)
    seed = request.pop("seed", 0)
    with merge.open_inference(args.artifact, operation="render", options=options,
                              strength=strength, output_type="text", native_request=request) as session:
        session.render(strength=strength, seed=seed, output_type="text", **request).save(args.output)
