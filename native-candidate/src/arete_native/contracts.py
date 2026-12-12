"""Allocation-free new-cohort options, explicit placement and current-core pins."""
import hashlib
import json
import math
from pathlib import Path

# Every paired profile runs on core 0.18.0 at 9700a8ef (joint2_core.json). Its
# anima_v2 and anima_v2_game modules are byte-identical to the earlier 123a1c9f
# lock (paired_core.json); only reference.py changed between the two commits.
PAIRED_CORE='9700a8efb031fb0f52380578ab9a4ec8e9c1393a'
JOINT2='particle-joint2-r16-v1'
JOINT2_INIT='joint2-fresh-downU-sqrt5-bankR2std1-otherKEEP-v1'
PAIRED='anima-2b-v2'
PAIRED_INIT='anima-fresh-downQR-sqrt5-bankR2std1-otherKEEP-v1'
PAIRED_PROFILES=(JOINT2,PAIRED)
PAIRED_PG_VERSION = "0.18.0"
PAIRED_PG_SOURCE_PROFILE = f"release-{PAIRED_PG_VERSION}"
CORE_REVISION='9700a8efb031fb0f52380578ab9a4ec8e9c1393a'
BACKEND='arete_native'
SOURCE_PROFILE='arete-native5120-unified-v20-explicit-placement-fresh-v1'
INITIALIZATION_POLICY='arete-kaiming-RMS-QR-zero-up-bank-R2-std1-v1'
PROTOCOL='arete-native-native-final-token-5120-and-finished-text-v1'
WEIGHT_POLICY='raw-no-weight-EMA'
MODEL='NousResearch/Arete-27B'
REVISION='108f0afbdcfaa1ceeda4a635004304dfff6d4da2'
DEFAULTS=dict(rank=8,particles=128,particle_dim=4,response_width=5120,base_precision='bfloat16',checkpointing=False)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_hash(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def architecture(options):
    profile = options.get("formulation", options.get("source_profile"))
    paired = profile in PAIRED_PROFILES
    defaults = dict(DEFAULTS, formulation=profile, rank=16, particles=256) if paired else DEFAULTS
    return {key: options.get(key, value) for key, value in defaults.items()}

def profile_options(options):
    profile = architecture(options).get("formulation")
    if profile in PAIRED_PROFILES:
        return profile, JOINT2_INIT if profile == JOINT2 else PAIRED_INIT, PAIRED_PG_VERSION, PAIRED_PG_SOURCE_PROFILE
    return SOURCE_PROFILE, INITIALIZATION_POLICY, "0.18.0", "release-0.18.0"



def single_placement(device='cpu'):
    if device not in('cpu','cuda:0','cuda:1'):raise ValueError('explicit supported single device required')
    return dict(kind='single',device=device,trainable_device=device)


def two_device_placement(*,layers=64,first_layers=32):
    """Complete explicit native block map, never auto/balanced/offload inference."""
    if type(layers)is not int or type(first_layers)is not int or not 1<=first_layers<layers:
        raise ValueError('explicit nonempty contiguous decoder partitions required')
    mapping={'model.visual':'cuda:0','model.language_model.embed_tokens':'cuda:0',
        'model.language_model.rotary_emb':'cuda:0'}
    mapping.update({'model.language_model.layers.'+str(n):'cuda:0'if n<first_layers else'cuda:1'for n in range(layers)})
    mapping.update({'model.language_model.norm':'cuda:1','lm_head':'cuda:1'})
    return dict(kind='explicit_two_cuda',device_map=mapping,trainable_device='cuda:1',first_layers=first_layers,
        owned_devices=[{'device':'cuda:0'},{'device':'cuda:1'}])


def validate_placement(placement,config):
    if not isinstance(placement,dict):raise ValueError('explicit product-owned placement required')
    if placement.get('kind')=='single':
        if placement!=single_placement(placement.get('device')):raise ValueError('exact single-device map required')
    elif placement.get('kind')=='explicit_two_cuda':
        layers=config['text_config']['num_hidden_layers']
        if placement!=two_device_placement(layers=layers,first_layers=placement.get('first_layers')):
            raise ValueError('exact complete native decoder/embed/vision/norm/head boundary map required')
    else:raise ValueError('no auto/balanced/quantized/CPU-offload placement')
    return placement


def rate_overrides(options):
    values={key:options[key]for key in('lr','d_lr_mult','prior_lr_mult')if key in options}
    for key,value in values.items():
        if type(value)not in(int,float)or not math.isfinite(value)or value<=0:raise ValueError('finite positive non-Boolean '+key)
    return values


def validate_profile(options):
    if(options.get('source_profile'),options.get('initialization_policy'),options.get('pg_version'),
        options.get('pg_source_profile'),options.get('penalty_input_domain'))!=(*profile_options(options),'continuous'):
        raise ValueError('explicit matching native source, initialization and continuous PG profile required')
    if 'ema_decay'not in options or options['ema_decay']is not None or options.get('ema')is not None:
        raise ValueError('explicit ema_decay=None required; all weight EMA refused')
    rate_overrides(options)


def validate_native_options(options,*,training=False):
    allowed={'model_dir','placement','formulation'}|set(DEFAULTS)
    if training:allowed|={'training_file','max_tokens','enable_thinking','steps','batch','seed','ema_decay','source_profile',
        'initialization_policy','pg_version','pg_source_profile','penalty_input_domain','lr','d_lr_mult','prior_lr_mult'}
    if options.get("formulation") not in (None, *PAIRED_PROFILES):
        raise ValueError("Unknown native training formulation")
    if set(options)-allowed:raise ValueError('unknown Arete native option; use literal common rates and explicit placement')
    if training:validate_profile(options)
    arch=architecture(options)
    if (arch['rank'],arch['particles'],arch['particle_dim'])!=((16,256,4) if arch.get('formulation') in PAIRED_PROFILES else (8,128,4))or any(type(arch[key])is not int for key in('rank','particles','particle_dim')):
        raise ValueError('native projection and particle dimensions must match the selected source profile')
    if type(arch['response_width'])is not int or arch['response_width']<1 or arch['base_precision']not in('float32','bfloat16')or type(arch['checkpointing'])is not bool:
        raise ValueError('full positive native response width and unquantized FP32/BF16 required')
    root=Path(options.get('model_dir',''))
    if not isinstance(options.get('model_dir'),str)or not root.is_dir():raise ValueError('explicit local model_dir required')
    config=json.loads((root/'config.json').read_text())
    if config.get('model_type')!='qwen3_5'or config['text_config']['hidden_size']!=arch['response_width']:
        raise ValueError('response width must equal the complete native Qwen3.5 hidden width')
    validate_placement(options.get('placement'),config)
    if training:
        for key,default,minimum,maximum in(('steps',4,1,2**31-1),('batch',2,2,512),('seed',7,0,2**63-100),('max_tokens',4096,1,32768)):
            value=options.get(key,default)
            if type(value)is not int or not minimum<=value<=maximum:raise ValueError('invalid bounded '+key)
        if type(options.get('enable_thinking',False))is not bool:raise ValueError('explicit Boolean thinking choice required')
        if not isinstance(options.get('training_file'),str)or not Path(options['training_file']).is_file():raise ValueError('matched local training_file required')


def validate_installed_core(profile=None):
    if profile in PAIRED_PROFILES:
        from importlib import metadata
        from particle_sliders import joint2
        if metadata.version("particlegan") != PAIRED_PG_VERSION:
            raise ValueError(f"{profile} requires ParticleGAN {PAIRED_PG_VERSION}")
        root = Path(joint2.__file__).parent
        lock = json.loads(Path(__file__).with_name("joint2_core.json").read_text())
        if lock["commit"] != PAIRED_CORE or any(file_hash(root / name) != expected
                                                for name, expected in lock["modules"].items()):
            raise ValueError("Paired core contents differ from the pinned 0.18.0 release")
        return

    from importlib import metadata
    lock=json.loads(Path(__file__).with_name('current_core.json').read_text());dist=metadata.distribution('particle-sliders-core')
    if dist.version!=lock['version']or lock['commit']!=CORE_REVISION:raise ValueError('exact current core0.18.0 source cohort required')
    for name,expected in lock['checked_api_files'].items():
        if file_hash(dist.locate_file('particle_sliders/'+name))!=expected:raise ValueError('current core Source differs:'+name)
