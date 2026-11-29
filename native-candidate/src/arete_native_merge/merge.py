"""Exact weighted native Arete projection banks on a shared frozen base."""
from particle_slider_merging.projections import routed_raw_provider


_native = routed_raw_provider("arete-llm", ('arete_native', 'arete_native95', 'arete-particle-sliders'))


def merge(request):
    if request["model"] not in ('arete-llm', 'arete', 'arete-particle-sliders'):
        raise ValueError("Unknown arete-llm product")
    return _native(dict(request, model="arete-llm"))


merge.open_inference = _native.open_inference
