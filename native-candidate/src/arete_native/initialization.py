"""Product-owned fresh policy and explicit restore context; no optimizer math."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from particlegan.init import R2Normal
from particle_sliders.initialization import (
    ComponentInitialization, InitializationReceipt, initialize_fresh_components,
)
from .contracts import CORE_REVISION, INITIALIZATION_POLICY, SOURCE_PROFILE, digest, file_hash


@dataclass(frozen=True)
class Construction:
    """Ephemeral intent passed BEFORE prepare/optimizers; never serialized as state."""
    mode: str
    cohort: str
    options_sha256: str
    initialization_json: str | None = None


def paired_identity(profile):
    from .contracts import PAIRED_CORE
    return dict(formulation=profile, core_revision=PAIRED_CORE, integration_source_sha256=file_hash(__file__))


def source_identity():
    return {"core_revision": CORE_REVISION, "product_source_profile": SOURCE_PROFILE,
            "initialization_policy": INITIALIZATION_POLICY,
            "integration_source_sha256": file_hash(__file__)}


def parameter_seed(seed, name):
    # Name isolation: insertion/reordering elsewhere cannot shift an existing draw.
    data = f"{INITIALIZATION_POLICY}:{seed}:{name}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % 2**63


def policies(adapter, critic, seed):
    if adapter.particles.ndim != 2 or adapter.particles.shape[1] != 4:
        raise ValueError("this declared Arete policy requires its actual four-coordinate host bank")
    scopes = {}
    for prefix, root in (("adapter", adapter), ("critic", critic)):
        for name, leaf in root.named_modules():
            if not any(p.requires_grad for p in leaf.parameters(recurse=False)):
                continue
            if leaf is adapter:  # The actual 128x4 particle Parameter is scoped below.
                if set(dict(leaf.named_parameters(recurse=False))) != {"particles"}:
                    raise ValueError("unexpected direct adapter parameters")
                continue
            if type(leaf) not in (nn.Linear, nn.Conv2d) or any(leaf.children()):
                raise ValueError("undeclared Arete trainable leaf: " + prefix + "." + name)
            key = prefix + "." + name
            seeds = {n: parameter_seed(seed, key + "." + n)
                     for n, p in leaf.named_parameters() if p.requires_grad and p.numel()}
            # Constructor laws are Kaiming(a=sqrt5), including AudioResponseCritic's
            # ordinary Linear leaves. QR preserves their declared RMS.
            scopes[key] = ComponentInitialization(leaf, "deterministic_orthogonal", seeds)
    holder = nn.Module()
    holder.register_parameter("particles", adapter.particles)  # Same original object.
    scopes["adapter.bank"] = ComponentInitialization(holder, "deterministic_orthogonal",
        {"particles": parameter_seed(seed, "adapter.bank.particles")},
        distributions={"particles": R2Normal(0.0, 1.0)})
    declared = {id(p) for scope in scopes.values() for p in scope.module.parameters() if p.requires_grad}
    actual = {id(p) for root in (adapter, critic) for p in root.parameters() if p.requires_grad}
    if declared != actual:
        raise ValueError("Arete initialization scopes must cover exactly owned trainables")
    return scopes


def validate_receipt(value, *, cohort):
    from .contracts import PAIRED_PROFILES, PAIRED_PG_VERSION, profile_options
    profile = value.get("formulation")
    if profile in PAIRED_PROFILES:
        if (value.get("policy") != profile_options(dict(source_profile=profile))[1]
                or value.get("source_identity") != paired_identity(profile)
                or value.get("cohort_id") != cohort or value.get("particlegan", {}).get("version") != PAIRED_PG_VERSION
                or value.get("completed_steps") != 0 or value.get("restored_from") is not None):
            raise ValueError("Paired initialization must match the original fresh source and cohort")
        return InitializationReceipt(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
    receipt = InitializationReceipt(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
    import particle_sliders.initialization as shared
    shared_source = Path(shared.__file__)
    expected_source = {"file": shared_source.name, "bytes": shared_source.stat().st_size,
                       "sha256": file_hash(shared_source)}
    if (not isinstance(cohort, str) or not cohort
            or type(value.get("completed_steps")) is not int
            or value.get("schema") != "particle-sliders-scoped-fresh-initialization-v1"
            or value.get("cohort_id") != cohort or value.get("source_identity") != source_identity()
            or value.get("completed_steps") != 0 or value.get("restored_from") is not None
            or value.get("helper_source") != expected_source
            or value.get("particlegan", {}).get("version") != "0.16.0"
            or value.get("particlegan", {}).get("initializer_source", {}).get("sha256") !=
               "251dd041951c579a82bcaa5f8c83ba1e465e89abb99a939a153f753c314dddfc"):
        raise ValueError("initialization receipt differs from this explicit fresh source cohort")
    return receipt


def initialize_owned(adapter, critic, construction, options):
    if (not isinstance(construction, Construction) or construction.mode not in {"fresh", "resume"}
            or construction.options_sha256 != digest(options)):
        raise ValueError("use open_training with explicit fresh/restore intent before optimizer construction")
    from .contracts import JOINT2, PAIRED_PROFILES
    profile = options.get("source_profile")
    if profile in PAIRED_PROFILES:
        if profile == JOINT2:
            from particle_sliders.joint2 import initialize_fresh
        else:
            from particle_sliders.anima_v2 import initialize_fresh
        if construction.mode == "resume":
            return validate_receipt(json.loads(construction.initialization_json), cohort=construction.cohort)
        result = initialize_fresh(adapter, critic, seed=options.get("seed", 7), particles=adapter.particles,
                                  cohort_id=construction.cohort, source_identity=paired_identity(profile))
        return validate_receipt(result, cohort=construction.cohort)
    scopes = policies(adapter, critic, options.get("seed", 7))
    if construction.mode == "fresh":
        if construction.initialization_json is not None:
            raise ValueError("fresh construction cannot carry a restored initialization receipt")
        return initialize_fresh_components(scopes, cohort_id=construction.cohort,
            source_identity=source_identity(), completed_steps=0, restored_from=None, optimizers=())
    if construction.initialization_json is None:
        raise ValueError("resume requires its original initialization receipt")
    value = json.loads(construction.initialization_json)
    receipt = validate_receipt(value, cohort=construction.cohort)
    # Validate names/shapes/seeds/method before constructing optimizers. No fresh
    # initializer runs, no old packet is rewritten and no loaded state is reset.
    if set(value["components"]) != set(scopes):
        raise ValueError("saved initialization scope names differ")
    for name, scope in scopes.items():
        saved = value["components"][name]
        current = {n: p for n, p in scope.module.named_parameters() if p.requires_grad and p.numel()}
        if saved["method"] != scope.method or saved["gain"] != scope.gain or set(saved["parameters"]) != set(current):
            raise ValueError("saved initialization methods/parameters differ")
        for parameter_name, parameter in current.items():
            entry = saved["parameters"][parameter_name]
            if (entry["seed"] != scope.parameter_seeds[parameter_name]
                    or entry["shape"] != list(parameter.shape) or entry["dtype"] != str(parameter.dtype)):
                raise ValueError("saved initialization parameter identity differs")
    return receipt


def construction_for(config, packet):
    if config.backend != 'arete_native':
        raise ValueError('historical Arete cohorts require their original source; no packet migration')
    if packet is None:
        return Construction("fresh", config.cohort, digest(config.options))
    from particle_sliders.lifecycle import _check_packet
    from particle_sliders.response import TRAINING
    _check_packet(packet)
    if packet["schema"] != TRAINING or packet["manifest"]["config"] != config.as_dict():
        raise ValueError("resume requires the exact new-cohort training packet/config")
    game = packet["payload"]["game"]
    if game["config"].get("pg_version") != config.options["pg_version"]:
        raise ValueError("historical PG packets retain their original source; no migration")
    value = deepcopy(game["config"]["backend"]["fresh_initialization"])
    receipt = validate_receipt(value, cohort=config.cohort)
    return Construction("resume", config.cohort, digest(config.options), receipt.canonical_json)
